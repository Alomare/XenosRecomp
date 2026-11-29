#include "shader.h"
#include "shader_recompiler.h"
#include "dxc_compiler.h"

#include <fstream>

static std::unique_ptr<uint8_t[]> readAllBytes(const char* filePath, size_t& fileSize)
{
    FILE* file = fopen(filePath, "rb");
    fseek(file, 0, SEEK_END);
    fileSize = ftell(file);
    fseek(file, 0, SEEK_SET);
    auto data = std::make_unique<uint8_t[]>(fileSize);
    fread(data.get(), 1, fileSize, file);
    fclose(file);
    return data;
}

static void writeAllBytes(const char* filePath, const void* data, size_t dataSize)
{
    FILE* file = fopen(filePath, "wb");
    fwrite(data, 1, dataSize, file);
    fclose(file);
}

struct RecompiledShader
{
    uint8_t* data = nullptr;
    IDxcBlob* dxil = nullptr;
    std::vector<uint8_t> spirv;
    uint32_t specConstantsMask = 0;
    bool failed = false;
};

int main(int argc, char** argv)
{
#ifndef XENOS_RECOMP_INPUT
    if (argc < 4)
    {
        printf("Usage: XenosRecomp [input path] [output path] [shader common header file path]");
        return 0;
    }
#endif

    const char* input =
#ifdef XENOS_RECOMP_INPUT 
        XENOS_RECOMP_INPUT
#else
        argv[1]
#endif
    ;

    const char* output =
#ifdef XENOS_RECOMP_OUTPUT 
        XENOS_RECOMP_OUTPUT
#else
        argv[2]
#endif
        ;
    
    const char* includeInput =
#ifdef XENOS_RECOMP_INCLUDE_INPUT
        XENOS_RECOMP_INCLUDE_INPUT
#else
        argv[3]
#endif
        ;

    size_t includeSize = 0;
    auto includeData = readAllBytes(includeInput, includeSize);
    std::string_view include(reinterpret_cast<const char*>(includeData.get()), includeSize);

    if (std::filesystem::is_directory(input))
    {
        std::vector<std::unique_ptr<uint8_t[]>> files;
        std::map<XXH64_hash_t, RecompiledShader> shaders;

        for (auto& file : std::filesystem::recursive_directory_iterator(input))
        {
            if (std::filesystem::is_directory(file))
            {
                continue;
            }
            
            size_t fileSize = 0;
            auto fileData = readAllBytes(file.path().string().c_str(), fileSize);
            bool foundAny = false;

            for (size_t i = 0; fileSize > sizeof(ShaderContainer) && i < fileSize - sizeof(ShaderContainer) - 1;)
            {
                auto shaderContainer = reinterpret_cast<const ShaderContainer*>(fileData.get() + i);
                size_t dataSize = shaderContainer->virtualSize + shaderContainer->physicalSize;

                // Containers built with debug information (flags 0x21) use the
                // fields at 0x1C and 0x20 for a second program's tables, after
                // the first one's; others have zeros there.
                const bool debugInformation = (shaderContainer->flags & 0xFF) == 0x21;
                if ((shaderContainer->flags & 0xFFFFFF00) == 0x102A1100 &&
                    dataSize <= (fileSize - i) &&
                    (debugInformation ?
                        (shaderContainer->field1C < shaderContainer->virtualSize && shaderContainer->field20 < shaderContainer->virtualSize) :
                        (shaderContainer->field1C == 0 && shaderContainer->field20 == 0)))
                {
                    XXH64_hash_t hash = XXH3_64bits(shaderContainer, dataSize);
                    auto shader = shaders.try_emplace(hash);
                    if (shader.second)
                    {
                        shader.first->second.data = fileData.get() + i;
                        foundAny = true;
                    }

                    i += dataSize;
                }
                else
                {
                    i += sizeof(uint32_t);
                }
            }

            if (foundAny)
                files.emplace_back(std::move(fileData));
        }

        std::atomic<uint32_t> progress = 0;
        std::atomic<uint32_t> failures = 0;

        // libstdc++ runs a parallel algorithm on one thread when the iterators are not random access, which a
        // std::map's are not, so the loop walks a vector of the map's entries.
        std::vector<decltype(&*shaders.begin())> shaderEntries;
        shaderEntries.reserve(shaders.size());
        for (auto& entry : shaders)
            shaderEntries.push_back(&entry);

        std::for_each(std::execution::par_unseq, shaderEntries.begin(), shaderEntries.end(), [&](auto* entry)
            {
                auto& hashShaderPair = *entry;
                auto& shader = hashShaderPair.second;

                thread_local ShaderRecompiler recompiler;
                recompiler = {};
                recompiler.recompile(shader.data, include);

                shader.specConstantsMask = recompiler.specConstantsMask;

                // XENOS_RECOMP_DUMP_ALL names a folder to write every shader's HLSL to, to read one.
                if (const char* folder = std::getenv("XENOS_RECOMP_DUMP_ALL"))
                {
                    std::ofstream file(std::filesystem::path(folder) / fmt::format("{:016X}.hlsl", hashShaderPair.first));
                    file << recompiler.out;
                }

                // Never freed: a worker thread ends while the process exits, and its destructor would call into
                // the DXC library after the library's own state is gone (a crash at exit on Linux).
                thread_local DxcCompiler* dxcCompiler = new DxcCompiler();

                // Release builds compile the asserts out, so report failed
                // shaders instead of crashing on them. XENOS_RECOMP_DUMP_FAILED
                // names a folder to write their HLSL to.
                auto dumpFailed = [&]()
                    {
                        if (const char* folder = std::getenv("XENOS_RECOMP_DUMP_FAILED"))
                        {
                            std::ofstream file(std::filesystem::path(folder) / fmt::format("{:016X}.hlsl", hashShaderPair.first));
                            file << recompiler.out;
                        }
                    };
#ifdef XENOS_RECOMP_DXIL
                shader.dxil = dxcCompiler->compile(recompiler.out, recompiler.isPixelShader, recompiler.specConstantsMask != 0, false);
                if (shader.dxil == nullptr)
                {
                    fmt::println("error: shader {:016X} failed to compile to DXIL", hashShaderPair.first);
                    dumpFailed();
                    shader.failed = true;
                    ++failures;
                    return;
                }
                assert(*(reinterpret_cast<uint32_t *>(shader.dxil->GetBufferPointer()) + 1) != 0 && "DXIL was not signed properly!");
#endif

                IDxcBlob* spirv = dxcCompiler->compile(recompiler.out, recompiler.isPixelShader, false, true);
                if (spirv == nullptr)
                {
                    fmt::println("error: shader {:016X} failed to compile to SPIR-V", hashShaderPair.first);
                    dumpFailed();
                    shader.failed = true;
                    ++failures;
                    return;
                }

                bool result = smolv::Encode(spirv->GetBufferPointer(), spirv->GetBufferSize(), shader.spirv, smolv::kEncodeFlagStripDebugInfo);
                assert(result);

                spirv->Release();

                size_t currentProgress = ++progress;
                if ((currentProgress % 10) == 0 || (currentProgress == shaders.size() - 1))
                    fmt::println("Recompiling shaders... {}%", currentProgress / float(shaders.size()) * 100.0f);
            });

        // The cache leaves failed shaders out; the runtime reports the ones
        // a game asks for.
        if (failures != 0)
            fmt::println("warning: {} of {} shaders failed to compile and are left out", failures.load(), shaders.size());

        fmt::println("Creating shader cache...");

        StringBuffer f;
        f.println("#include \"shader_cache.h\"");
        f.println("ShaderCacheEntry g_shaderCacheEntries[] = {{");

        std::vector<uint8_t> dxil;
        std::vector<uint8_t> spirv;

        size_t entryCount = 0;
        for (auto& [hash, shader] : shaders)
        {
            if (shader.failed)
                continue;

            ++entryCount;
            f.println("\t{{ 0x{:X}, {}, {}, {}, {}, {} }},",
                hash, dxil.size(), (shader.dxil != nullptr) ? shader.dxil->GetBufferSize() : 0, spirv.size(), shader.spirv.size(), shader.specConstantsMask);

            if (shader.dxil != nullptr)
            {
                dxil.insert(dxil.end(), reinterpret_cast<uint8_t *>(shader.dxil->GetBufferPointer()),
                    reinterpret_cast<uint8_t *>(shader.dxil->GetBufferPointer()) + shader.dxil->GetBufferSize());
            }
            
            spirv.insert(spirv.end(), shader.spirv.begin(), shader.spirv.end());
        }

        f.println("}};");

        fmt::println("Compressing DXIL cache...");

        int level = ZSTD_maxCLevel();

#ifdef XENOS_RECOMP_DXIL
        std::vector<uint8_t> dxilCompressed(ZSTD_compressBound(dxil.size()));
        dxilCompressed.resize(ZSTD_compress(dxilCompressed.data(), dxilCompressed.size(), dxil.data(), dxil.size(), level));

        f.print("const uint8_t g_compressedDxilCache[] = {{");

        for (auto data : dxilCompressed)
            f.print("{},", data);

        f.println("}};");
        f.println("const size_t g_dxilCacheCompressedSize = {};", dxilCompressed.size());
        f.println("const size_t g_dxilCacheDecompressedSize = {};", dxil.size());
#endif

        fmt::println("Compressing SPIRV cache...");

        std::vector<uint8_t> spirvCompressed(ZSTD_compressBound(spirv.size()));
        spirvCompressed.resize(ZSTD_compress(spirvCompressed.data(), spirvCompressed.size(), spirv.data(), spirv.size(), level));

        f.print("const uint8_t g_compressedSpirvCache[] = {{");

        for (auto data : spirvCompressed)
            f.print("{},", data);

        f.println("}};");

        f.println("const size_t g_spirvCacheCompressedSize = {};", spirvCompressed.size());
        f.println("const size_t g_spirvCacheDecompressedSize = {};", spirv.size());
        f.println("const size_t g_shaderCacheEntryCount = {};", entryCount);

        writeAllBytes(output, f.out.data(), f.out.size());
    }
    else
    {
        ShaderRecompiler recompiler;
        size_t fileSize;
        recompiler.recompile(readAllBytes(input, fileSize).get(), include);
        writeAllBytes(output, recompiler.out.data(), recompiler.out.size());
    }

    return 0;
}
