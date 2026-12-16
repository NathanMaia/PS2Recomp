#include "MiniTest.h"
#include "ps2recomp/code_generator.h"
#include "ps2recomp/instructions.h"
#include "ps2recomp/ps2_recompiler.h"
#include "ps2recomp/r5900_decoder.h"
#include "ps2recomp/types.h"
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <utility>

using namespace ps2recomp;

static Instruction makeBranch(uint32_t address, uint32_t targetOffsetWords)
{
    Instruction inst;
    inst.address = address;
    inst.raw = 0x10000000 | (address & 0xFFFF); // arbitrary debug value
    inst.opcode = OPCODE_BEQ;
    inst.rs = 1;
    inst.rt = 1; // always equal
    inst.simmediate = static_cast<uint32_t>(targetOffsetWords);
    inst.isBranch = true;
    inst.hasDelaySlot = true;
    return inst;
}

static Instruction makeNop(uint32_t address)
{
    Instruction inst;
    inst.address = address;
    inst.raw = 0;
    inst.opcode = OPCODE_ADDIU;
    inst.rt = 0; // encode as nop in translator
    inst.hasDelaySlot = false;
    return inst;
}

static uint32_t signExtend16(uint16_t value)
{
    return static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(value)));
}

static Instruction makeIType(uint32_t address, uint32_t opcode, uint8_t rs, uint8_t rt, uint16_t immediate)
{
    Instruction inst{};
    inst.address = address;
    inst.opcode = opcode;
    inst.rs = rs;
    inst.rt = rt;
    inst.immediate = immediate;
    inst.simmediate = signExtend16(immediate);
    inst.raw = (opcode << 26) | (static_cast<uint32_t>(rs) << 21) |
               (static_cast<uint32_t>(rt) << 16) | immediate;
    return inst;
}

static Instruction makeLui(uint32_t address, uint8_t rt, uint16_t immediate)
{
    return makeIType(address, OPCODE_LUI, 0, rt, immediate);
}

static Instruction makeOri(uint32_t address, uint8_t rt, uint8_t rs, uint16_t immediate)
{
    return makeIType(address, OPCODE_ORI, rs, rt, immediate);
}

static Instruction makeAddiu(uint32_t address, uint8_t rt, uint8_t rs, uint16_t immediate)
{
    return makeIType(address, OPCODE_ADDIU, rs, rt, immediate);
}

static Instruction makeLw(uint32_t address, uint8_t rt, uint8_t rs, uint16_t immediate)
{
    return makeIType(address, OPCODE_LW, rs, rt, immediate);
}

static Instruction makeSw(uint32_t address, uint8_t rt, uint8_t rs, uint16_t immediate)
{
    return makeIType(address, OPCODE_SW, rs, rt, immediate);
}

static std::string readFileFromCandidates(const std::vector<std::string> &candidates)
{
    for (const auto &path : candidates)
    {
        std::ifstream file(path);
        if (file)
        {
            std::ostringstream ss;
            ss << file.rdbuf();
            return ss.str();
        }
    }
    return {};
}

static std::vector<uint32_t> parseEnumValues(const std::string &text, const std::string &prefix)
{
    std::vector<uint32_t> values;
    std::regex re("\\b(" + prefix + "[A-Za-z0-9_]+)\\b\\s*=\\s*0x([0-9A-Fa-f]+)");
    for (auto it = std::sregex_iterator(text.begin(), text.end(), re); it != std::sregex_iterator(); ++it)
    {
        const auto &match = *it;
        uint32_t value = static_cast<uint32_t>(std::stoul(match[2].str(), nullptr, 16));
        values.push_back(value);
    }
    return values;
}

static Instruction makeJal(uint32_t address, uint32_t target)
{
    Instruction inst{};
    inst.address = address;
    inst.opcode = OPCODE_JAL;
    inst.target = (target >> 2) & 0x3FFFFFF;
    inst.hasDelaySlot = true;
    inst.raw = (OPCODE_JAL << 26) | inst.target;
    return inst;
}

static Instruction makeJalr(uint32_t address, uint8_t rs, uint8_t rd)
{
    Instruction inst{};
    inst.address = address;
    inst.opcode = OPCODE_SPECIAL;
    inst.function = SPECIAL_JALR;
    inst.rs = rs;
    inst.rd = rd; // Destination for link address (default 31)
    inst.hasDelaySlot = true;
    inst.raw = (OPCODE_SPECIAL << 26) | (rs << 21) | (0 << 16) | (rd << 11) | (0 << 6) | SPECIAL_JALR;
    return inst;
}

static Instruction makeJr(uint32_t address, uint8_t rs)
{
    Instruction inst{};
    inst.address = address;
    inst.opcode = OPCODE_SPECIAL;
    inst.function = SPECIAL_JR;
    inst.rs = rs;
    inst.hasDelaySlot = true;
    inst.raw = (OPCODE_SPECIAL << 26) | (rs << 21) | SPECIAL_JR;
    return inst;
}

static Instruction makeSyscall(uint32_t address)
{
    Instruction inst{};
    inst.address = address;
    inst.opcode = OPCODE_SPECIAL;
    inst.function = SPECIAL_SYSCALL;
    inst.hasDelaySlot = false;
    inst.raw = (OPCODE_SPECIAL << 26) | SPECIAL_SYSCALL;
    return inst;
}

static void printGeneratedCode(const std::string& name, const std::string& code)
{
#ifdef PRINT_GENERATED_CODE
    std::cout << "=== Generated Code for " << name << " ===" << std::endl;
    std::cout << code << std::endl;
    std::cout << "========================================" << std::endl;
#endif
}

void register_code_generator_tests()
{
    MiniTest::Case("CodeGenerator", [](TestCase &tc)
                   {
    tc.Run("R5900 SQRT.S reads ft while other unary operations read fs", [](TestCase &t) {
        CodeGenerator gen({}, {});
        R5900Decoder decoder;
        for (unsigned source = 0; source < 32; ++source) {
            for (unsigned destination = 0; destination < 32; ++destination) {
                const uint32_t raw = (OPCODE_COP1 << 26) | (COP1_S << 21) |
                                     (source << 16) | (destination << 6) | COP1_S_SQRT;
                const auto inst = decoder.decodeInstruction(0x1000, raw);
                const auto generated = gen.translateInstruction(inst);
                const std::string expected = "ctx->f[" + std::to_string(destination) +
                    "] = FPU_SQRT_S(ctx->f[" + std::to_string(source) + "]);";
                t.IsTrue(generated.find(expected) != std::string::npos,
                         "SQRT.S operand comes from instruction bits 20:16");
            }
        }
        const uint32_t rawAbs = (OPCODE_COP1 << 26) | (COP1_S << 21) |
                                (7u << 11) | (3u << 6) | COP1_S_ABS;
        const auto absolute = gen.translateInstruction(decoder.decodeInstruction(0x1000, rawAbs));
        t.IsTrue(absolute.find("ctx->f[3] = FPU_ABS_S(ctx->f[7]);") != std::string::npos,
                 "ABS.S keeps its different fs operand encoding");
    });

    tc.Run("RSQRT keeps its numerator on the FPU and in VU0 macro mode", [](TestCase &t) {
        CodeGenerator gen({}, {});
        R5900Decoder decoder;
        const uint32_t rawFpu = (OPCODE_COP1 << 26) | (COP1_S << 21) | (4u << 16) |
                                (9u << 11) | (2u << 6) | COP1_S_RSQRT;
        const auto fpu = gen.translateInstruction(decoder.decodeInstruction(0x1000, rawFpu));
        t.IsTrue(fpu.find("ctx->f[2] = ps2_fpu_rsqrt_s(ctx->f[9], ctx->f[4], &ctx->fcr31);") != std::string::npos,
                 "RSQRT.S uses saturating R5900 COP1 rsqrt helper");

        const uint32_t rawDiv = (OPCODE_COP1 << 26) | (COP1_S << 21) | (4u << 16) |
                                (9u << 11) | (2u << 6) | COP1_S_DIV;
        const auto div = gen.translateInstruction(decoder.decodeInstruction(0x1000, rawDiv));
        t.IsTrue(div.find("ctx->f[2] = ps2_fpu_div_s(ctx->f[9], ctx->f[4], &ctx->fcr31);") != std::string::npos,
                 "DIV.S uses saturating R5900 COP1 div helper");

        // vrsqrt Q, vf12x, vf6x, as Dragon Quest VIII's distance constraints use it.
        const auto vu = gen.translateInstruction(decoder.decodeInstruction(0x1000, 0x4a0663beu));
        const size_t numerator = vu.find("ctx->vu0_vf[12], ctx->vu0_vf[12], _MM_SHUFFLE(0,0,0,0)");
        const size_t radicand = vu.find("ctx->vu0_vf[6], ctx->vu0_vf[6], _MM_SHUFFLE(0,0,0,0)");
        t.IsTrue(numerator != std::string::npos && radicand != std::string::npos && numerator < radicand,
                 "VRSQRT reads fs.fsf as the numerator and ft.ftf as the radicand");
        t.IsTrue(vu.find("ctx->vu0_q = ps2_fpu_rsqrt_s(fs, std::fabs(ft), nullptr);") != std::string::npos,
                 "VRSQRT uses |ft| and saturates");
    });

    tc.Run("VDIV, VSQRT and VFTOI use the saturating helpers", [](TestCase &t) {
        CodeGenerator gen({}, {});
        Instruction inst{};
        inst.rd = 1;
        inst.rt = 2;
        inst.vectorInfo.vectorField = 0xF;

        const auto div = gen.translateVU_VDIV(inst);
        t.IsTrue(div.find("ctx->vu0_q = ps2_fpu_div_s(fs, ft, nullptr);") != std::string::npos,
                 "VDIV uses the saturating div helper");

        const auto sqrt = gen.translateVU_VSQRT(inst);
        t.IsTrue(sqrt.find("ctx->vu0_q = ps2_fpu_sqrt_s(ft);") != std::string::npos,
                 "VSQRT uses the saturating sqrt helper");

        const auto ftoi = gen.translateVU_VFTOI(inst, 4);
        t.IsTrue(ftoi.find("__m128i res_i = ps2_vu_ftoi(src);") != std::string::npos,
                 "VFTOI truncates and saturates on positive overflow");
    });

    tc.Run("MOVZ and MOVN move only the low 64 bits of the GPR", [](TestCase &t) {
        CodeGenerator gen({}, {});
        R5900Decoder decoder;
        // SPECIAL rs=4 rt=3 rd=2; funct 0x0A is MOVZ and 0x0B is MOVN.
        const auto movz = gen.translateInstruction(decoder.decodeInstruction(0x1000, 0x0083100Au));
        const auto movn = gen.translateInstruction(decoder.decodeInstruction(0x1000, 0x0083100Bu));
        t.IsTrue(movz.find("SET_GPR_U64(ctx, 2, GPR_U64(ctx, 4));") != std::string::npos,
                 "MOVZ copies the low 64 bits");
        t.IsTrue(movn.find("SET_GPR_U64(ctx, 2, GPR_U64(ctx, 4));") != std::string::npos,
                 "MOVN copies the low 64 bits");
        t.IsTrue(movz.find("SET_GPR_VEC") == std::string::npos && movn.find("SET_GPR_VEC") == std::string::npos,
                 "MOVZ and MOVN do not write the upper 64 bits");
    });

    tc.Run("SYSCALL publishes its continuation before entering the runtime", [](TestCase &t) {
        Function func;
        func.name = "syscall_resume";
        func.start = 0x9000;
        func.end = 0x9008;
        func.isRecompiled = true;

        Instruction syscall{};
        syscall.address = 0x9000;
        syscall.opcode = OPCODE_SPECIAL;
        syscall.function = SPECIAL_SYSCALL;
        syscall.raw = (0x44u << 6) | SPECIAL_SYSCALL;

        Instruction after = makeNop(0x9004);

        CodeGenerator gen({}, {});
        const std::string generated = gen.generateFunction(func, {syscall, after}, false);
        const size_t continuation = generated.find("ctx->pc = 0x9004u;");
        const size_t dispatch = generated.find("runtime->handleSyscall(rdram, ctx, 0x44u);");

        t.IsTrue(continuation != std::string::npos,
                 "generated syscall must publish the next guest PC");
        t.IsTrue(dispatch != std::string::npos,
                 "generated syscall must still dispatch the encoded syscall");
        t.IsTrue(continuation < dispatch,
                 "the continuation PC must be visible before a syscall can transfer to the scheduler");
    });

    tc.Run("R5900 MULT writes rd when rd is non-zero", [](TestCase &t) {
        CodeGenerator gen({}, {});

        Instruction mult{};
        mult.opcode = OPCODE_SPECIAL;
        mult.function = SPECIAL_MULT;
        mult.rs = 4;
        mult.rt = 5;
        mult.rd = 3;

        std::string generated = gen.translateInstruction(mult);
        printGeneratedCode("R5900 MULT writes rd when rd is non-zero", generated);

        t.IsTrue(generated.find("SET_GPR_S32(ctx, 3, (int32_t)result);") != std::string::npos,
                 "MULT should write low product to rd on R5900");

        mult.rd = 0;
        generated = gen.translateInstruction(mult);
        t.IsTrue(generated.find("SET_GPR_S32(") == std::string::npos,
                 "MULT should not write rd when rd is zero");
    });

    tc.Run("R5900 MMI MULT1 writes rd when rd is non-zero", [](TestCase &t) {
        CodeGenerator gen({}, {});

        Instruction mult1{};
        mult1.opcode = OPCODE_MMI;
        mult1.isMMI = true;
        mult1.function = MMI_MULT1;
        mult1.rs = 8;
        mult1.rt = 9;
        mult1.rd = 10;

        std::string generated = gen.translateInstruction(mult1);
        printGeneratedCode("R5900 MMI MULT1 writes rd when rd is non-zero", generated);

        t.IsTrue(generated.find("SET_GPR_S32(ctx, 10, (int32_t)result);") != std::string::npos,
                 "MULT1 should write low product to rd on R5900");
    });

    tc.Run("constant MMIO store emits direct runtime store", [](TestCase &t) {
        Function func;
        func.name = "mmio_store";
        func.start = 0x1000;
        func.end = 0x1010;
        func.isRecompiled = true;

        std::vector<Instruction> instructions;
        instructions.push_back(makeLui(0x1000, 1, 0x1000));
        instructions.push_back(makeOri(0x1004, 1, 1, 0xE020));
        instructions.push_back(makeSw(0x1008, 2, 1, 0));

        CodeGenerator gen({}, {});
        std::string generated = gen.generateFunction(func, instructions, false);
        printGeneratedCode("constant MMIO store emits direct runtime store", generated);

        t.IsTrue(generated.find("runtime->Store32(rdram, ctx, 0x1000E020u, GPR_U32(ctx, 2));") != std::string::npos,
                 "constant MMIO SW should emit a direct runtime Store32");
        t.IsTrue(generated.find("WRITE32(ADD32(GPR_U32(ctx, 1)") == std::string::npos,
                 "constant MMIO SW should not go through WRITE32 address classification");
    });

    tc.Run("MMIO store takes its address from register constants", [](TestCase &t) {
        Function func;
        func.name = "mmio_registers";
        func.start = 0x1000;
        func.end = 0x100C;
        func.isRecompiled = true;

        std::vector<Instruction> instructions;
        instructions.push_back(makeLui(0x1000, 1, 0x1000));
        instructions.push_back(makeOri(0x1004, 1, 1, 0x2010));
        instructions.push_back(makeSw(0x1008, 2, 1, 0));
        instructions.back().isMmio = true;

        CodeGenerator gen({}, {});
        std::string generated = gen.generateFunction(func, instructions, false);
        printGeneratedCode("MMIO store takes its address from register constants", generated);

        t.IsTrue(generated.find("runtime->Store32(rdram, ctx, 0x10002010u, GPR_U32(ctx, 2));") != std::string::npos,
                 "MMIO SW should use the address resolved from the registers");
        t.IsTrue(generated.find("// MMIO") != std::string::npos, "MMIO SW should keep the // MMIO marker");
        t.IsTrue(generated.find("// MMIO: 0x") == std::string::npos, "MMIO marker should not carry a table address");
    });

    tc.Run("MMIO load with dynamic base uses the runtime with the dynamic address", [](TestCase &t) {
        Instruction lw = makeLw(0x1000, 2, 4, 0x10);
        lw.isMmio = true;

        CodeGenerator gen({}, {});
        const std::string generated = gen.translateInstruction(lw);

        t.IsTrue(generated.find("runtime->Load32(rdram, ctx, ADD32(GPR_U32(ctx, 4), 16))") != std::string::npos,
                 "MMIO LW without a resolved address should call runtime->Load32 with the dynamic address");
    });

    tc.Run("constant RDRAM load and store emit fast memory access", [](TestCase &t) {
        Function func;
        func.name = "rdram_access";
        func.start = 0x2000;
        func.end = 0x2014;
        func.isRecompiled = true;

        std::vector<Instruction> instructions;
        instructions.push_back(makeLui(0x2000, 1, 0x0012));
        instructions.push_back(makeOri(0x2004, 1, 1, 0x3450));
        instructions.push_back(makeLw(0x2008, 3, 1, 0x0010));
        instructions.push_back(makeSw(0x200C, 4, 1, 0x0014));

        CodeGenerator gen({}, {});
        std::string generated = gen.generateFunction(func, instructions, false);
        printGeneratedCode("constant RDRAM load and store emit fast memory access", generated);

        t.IsTrue(generated.find("SET_GPR_S32(ctx, 3, (int32_t)FAST_READ32(0x123460u));") != std::string::npos,
                 "constant RDRAM LW should emit FAST_READ32 with the resolved address");
        t.IsTrue(generated.find("FAST_WRITE32(0x123464u, _value);") != std::string::npos,
                 "constant RDRAM SW should emit FAST_WRITE32 with the resolved address");
        t.IsTrue(generated.find("READ32(ADD32(GPR_U32(ctx, 1)") == std::string::npos,
                 "constant RDRAM LW should not go through READ32 address classification");
        t.IsTrue(generated.find("WRITE32(ADD32(GPR_U32(ctx, 1)") == std::string::npos,
                 "constant RDRAM SW should not go through WRITE32 address classification");
    });

    tc.Run("LWU zero-extends the loaded word into a 64-bit register", [](TestCase &t) {
        CodeGenerator gen({}, {});
        const std::string generated = gen.translateInstruction(makeIType(0x1000, OPCODE_LWU, 4, 2, 8));

        t.IsTrue(generated.find("SET_GPR_U64(ctx, 2, (uint64_t)(uint32_t)READ32(ADD32(GPR_U32(ctx, 4), 8)));") != std::string::npos,
                 "LWU should zero-extend the 32-bit read to 64 bits");
    });

    tc.Run("128-bit loads and stores ignore the low four address bits", [](TestCase &t) {
        CodeGenerator gen({}, {});

        const std::string lq = gen.translateInstruction(makeIType(0x1000, OPCODE_LQ, 4, 2, 8));
        t.IsTrue(lq.find("SET_GPR_VEC(ctx, 2, READ128(((ADD32(GPR_U32(ctx, 4), 8)) & ~0xFu)));") != std::string::npos,
                 "LQ should align the dynamic address to 16 bytes");

        const std::string sq = gen.translateInstruction(makeIType(0x1000, OPCODE_SQ, 4, 2, 8));
        t.IsTrue(sq.find("WRITE128(((ADD32(GPR_U32(ctx, 4), 8)) & ~0xFu), GPR_VEC(ctx, 2));") != std::string::npos,
                 "SQ should align the dynamic address to 16 bytes");

        const std::string lqc2 = gen.translateInstruction(makeIType(0x1000, OPCODE_LDC2, 4, 2, 8));
        t.IsTrue(lqc2.find("ctx->vu0_vf[2] = _mm_castsi128_ps(READ128(((ADD32(GPR_U32(ctx, 4), 8)) & ~0xFu)));") != std::string::npos,
                 "LQC2 should align the dynamic address to 16 bytes");

        const std::string sqc2 = gen.translateInstruction(makeIType(0x1000, OPCODE_SDC2, 4, 2, 8));
        t.IsTrue(sqc2.find("WRITE128(((ADD32(GPR_U32(ctx, 4), 8)) & ~0xFu), _mm_castps_si128(ctx->vu0_vf[2]));") != std::string::npos,
                 "SQC2 should align the dynamic address to 16 bytes");

        Function func;
        func.name = "lq_constant_alignment";
        func.start = 0x2000;
        func.end = 0x200C;
        func.isRecompiled = true;

        std::vector<Instruction> instructions;
        instructions.push_back(makeLui(0x2000, 1, 0x0012));
        instructions.push_back(makeOri(0x2004, 1, 1, 0x3458));
        instructions.push_back(makeIType(0x2008, OPCODE_LQ, 1, 3, 0));

        const std::string generated = gen.generateFunction(func, instructions, false);
        printGeneratedCode("LQ constant address is aligned to 16 bytes", generated);
        t.IsTrue(generated.find("FAST_READ128(0x123450u)") != std::string::npos,
                 "constant LQ address 0x123458 should resolve to the 16-byte aligned 0x123450");

        Function storeFunc;
        storeFunc.name = "sq_constant_alignment";
        storeFunc.start = 0x2000;
        storeFunc.end = 0x200C;
        storeFunc.isRecompiled = true;

        std::vector<Instruction> storeInstructions;
        storeInstructions.push_back(makeLui(0x2000, 1, 0x0012));
        storeInstructions.push_back(makeOri(0x2004, 1, 1, 0x3458));
        storeInstructions.push_back(makeIType(0x2008, OPCODE_SQ, 1, 3, 0));

        const std::string storeGenerated = gen.generateFunction(storeFunc, storeInstructions, false);
        printGeneratedCode("SQ constant address is aligned to 16 bytes", storeGenerated);
        t.IsTrue(storeGenerated.find("FAST_WRITE128(0x123450u") != std::string::npos,
                 "constant SQ address 0x123458 should resolve to the 16-byte aligned 0x123450");
    });

    tc.Run("known GIF DMA MMIO sequence emits native kick helper", [](TestCase &t) {
        Function func;
        func.name = "gif_dma_kick";
        func.start = 0x3000;
        func.end = 0x3030;
        func.isRecompiled = true;

        std::vector<Instruction> instructions;
        instructions.push_back(makeAddiu(0x3000, 2, 0, 4));
        instructions.push_back(makeLui(0x3004, 1, 0x1000));
        instructions.push_back(makeOri(0x3008, 1, 1, 0xE020));
        instructions.push_back(makeSw(0x300C, 2, 1, 0));
        instructions.push_back(makeLui(0x3010, 1, 0x1000));
        instructions.push_back(makeOri(0x3014, 1, 1, 0xE010));
        instructions.push_back(makeSw(0x3018, 2, 1, 0));
        instructions.push_back(makeLui(0x301C, 1, 0x1000));
        instructions.push_back(makeOri(0x3020, 1, 1, 0xA030));
        instructions.push_back(makeSw(0x3024, 4, 1, 0));
        instructions.push_back(makeAddiu(0x3028, 5, 0, 0x0105));
        instructions.push_back(makeAddiu(0x302C, 1, 1, 0xFFD0));
        instructions.push_back(makeSw(0x3030, 5, 1, 0));

        CodeGenerator gen({}, {});
        std::string generated = gen.generateFunction(func, instructions, false);
        printGeneratedCode("known GIF DMA MMIO sequence emits native kick helper", generated);

        t.IsTrue(generated.find("uint32_t gifDmaKickValue_3024_2 = GPR_U32(ctx, 4);") != std::string::npos,
                 "dynamic GIF TADR source should be captured when the store is coalesced");
        t.IsTrue(generated.find("runtime->kickGifDmaChainFromMMIO(rdram, ctx, 0x4u, 0x4u, gifDmaKickValue_3024_2, 0x105u);") != std::string::npos,
                 "known GIF DMA MMIO stores should coalesce into the native kick helper");
        t.IsTrue(generated.find("runtime->Store32(rdram, ctx, 0x1000E020u") == std::string::npos,
                 "coalesced D_PCR store should not remain as an individual Store32");
        t.IsTrue(generated.find("runtime->Store32(rdram, ctx, 0x1000A000u") == std::string::npos,
                 "coalesced GIF CHCR store should not remain as an individual Store32");
    });

    tc.Run("GIF DMA kick coalesces when CHCR store is a return delay slot", [](TestCase &t) {
        Function func;
        func.name = "loadImage_like";
        func.start = 0x2E7C90;
        func.end = 0x2E7CC8;
        func.isRecompiled = true;

        std::vector<Instruction> instructions;
        instructions.push_back(makeBranch(0x2E7C90, 2));
        instructions.push_back(makeLui(0x2E7C94, 5, 0x1000));
        instructions.push_back(makeLui(0x2E7C98, 5, 0x1000));
        instructions.push_back(makeAddiu(0x2E7C9C, 6, 0, 4));
        instructions.push_back(makeOri(0x2E7CA0, 3, 5, 0xE020));
        instructions.push_back(makeSw(0x2E7CA4, 6, 3, 0));
        instructions.push_back(makeOri(0x2E7CA8, 3, 5, 0xE010));
        instructions.push_back(makeSw(0x2E7CAC, 6, 3, 0));
        instructions.push_back(makeOri(0x2E7CB0, 3, 5, 0xA030));
        instructions.push_back(makeSw(0x2E7CB4, 4, 3, 0));
        instructions.push_back(makeAddiu(0x2E7CB8, 4, 0, 0x0105));
        instructions.push_back(makeOri(0x2E7CBC, 3, 5, 0xA000));
        instructions.push_back(makeJr(0x2E7CC0, 31));
        instructions.push_back(makeSw(0x2E7CC4, 4, 3, 0));

        CodeGenerator gen({}, {});
        std::string generated = gen.generateFunction(func, instructions, false);
        printGeneratedCode("GIF DMA kick coalesces when CHCR store is a return delay slot", generated);

        t.IsTrue(generated.find("label_2e7c9c:") != std::string::npos,
                 "test should cover a branch target inside the GIF DMA setup");
        t.IsTrue(generated.find("uint32_t gifDmaKickValue_2e7cb4_2 = GPR_U32(ctx, 4);") != std::string::npos,
                 "TADR value should be captured before a0 is reused for CHCR");
        t.IsTrue(generated.find("ctx->in_delay_slot = true;") != std::string::npos,
                 "coalesced helper should still run as the return delay slot");
        t.IsTrue(generated.find("runtime->kickGifDmaChainFromMMIO(rdram, ctx, 0x4u, 0x4u, gifDmaKickValue_2e7cb4_2, 0x105u);") != std::string::npos,
                 "loadImage-like GIF DMA stores should coalesce into the native kick helper");
        t.IsTrue(generated.find("WRITE32(ADD32(GPR_U32(ctx, 3), 0), GPR_U32(ctx, 4));") == std::string::npos,
                 "coalesced delay-slot CHCR store should not remain as an individual WRITE32");
    });

        tc.Run("emits labels and gotos for internal branches", [](TestCase &t) {
            Function func;
            func.name = "test_func";
            func.start = 0x1000;
        func.end = 0x1020;
        func.isRecompiled = true;
        func.isStub = false;

        // Build a small function:
        // 0x1000: nop
        // 0x1004: beq $1,$1, target (0x100c) with delay slot at 0x1008
        // 0x1008: nop (delay slot)
        // 0x100c: nop (branch target)
        // 0x1010: nop (fallthrough)
        std::vector<Instruction> instructions;
        instructions.push_back(makeNop(0x1000));
        instructions.push_back(makeBranch(0x1004, 1)); // target = 0x1004 + 4 + (1<<2) = 0x100c
        instructions.push_back(makeNop(0x1008));       // delay slot
        instructions.push_back(makeNop(0x100c));       // branch target
        instructions.push_back(makeNop(0x1010));       // extra

        CodeGenerator gen({}, {});
        std::string generated = gen.generateFunction(func, instructions, false);
        printGeneratedCode("emits labels and gotos for internal branches", generated);

        t.IsTrue(generated.find("label_100c:") != std::string::npos, "branch target should emit a label");
        t.IsTrue(generated.find("goto label_100c;") != std::string::npos, "internal branch should jump via goto");
        t.IsTrue(generated.find("label_1008:") == std::string::npos, "delay slot without incoming branch should not get a label");
    });

    tc.Run("labels delay slot when it is a branch target", [](TestCase &t) {
        Function func;
        func.name = "delay_slot_label";
        func.start = 0x2000;
        func.end = 0x2020;
        func.isRecompiled = true;
        func.isStub = false;

        // Branch at 0x2000 targets 0x2004 (its own delay slot)
        std::vector<Instruction> instructions;
        instructions.push_back(makeBranch(0x2000, 0)); // target = 0x2004
        instructions.push_back(makeNop(0x2004));       // delay slot and target
        instructions.push_back(makeNop(0x2008));       // extra

        CodeGenerator gen({}, {});
        std::string generated = gen.generateFunction(func, instructions, false);
        printGeneratedCode("labels delay slot when it is a branch target", generated);

        t.IsTrue(generated.find("label_2004:") != std::string::npos, "delay slot that is a target should emit a label");
        t.IsTrue(generated.find("goto label_2004;") != std::string::npos, "branch to delay slot should use goto");
    });

    tc.Run("control-flow analysis keeps same-function JAL target internal and promotes only the return pc", [](TestCase &t) {
        Function func;
        func.name = "same_function_call";
        func.start = 0x1000;
        func.end = 0x101C;
        func.isRecompiled = true;
        func.isStub = false;

        std::vector<Instruction> instructions;
        instructions.push_back(makeJal(0x1000, 0x100C));
        instructions.push_back(makeNop(0x1004));
        instructions.push_back(makeNop(0x1008));
        instructions.push_back(makeNop(0x100C));
        instructions.push_back(makeNop(0x1010));
        instructions.push_back(makeJr(0x1014, 31));
        instructions.push_back(makeNop(0x1018));

        std::vector<Function> functions{func};
        std::vector<Section> sections = {
            {".text", 0x1000u, 0x100u, 0u, true, false, false, true, nullptr}
        };

        CodeGenerator gen({}, sections);
        CodeGenerator::AnalysisResult analysis =
            gen.collectInternalBranchTargets(func, instructions, &functions);

        t.IsTrue(analysis.entryPoints.contains(0x100Cu),
                 "same-function JAL target should stay as an internal label target");
        t.IsTrue(analysis.resumeEntryPoints.contains(0x1008u),
                 "same-function JAL should mark the fallthrough pc as resumable");
        t.IsFalse(analysis.externalEntryPoints.contains(0x100Cu),
                  "same-function JAL target should not become an external entry candidate");
    });

    tc.Run("control-flow analysis reports cross-function mid-function jumps as external entry candidates", [](TestCase &t) {
        Function caller;
        caller.name = "caller";
        caller.start = 0x4000;
        caller.end = 0x4008;
        caller.isRecompiled = true;
        caller.isStub = false;

        Function target;
        target.name = "target";
        target.start = 0x5000;
        target.end = 0x5010;
        target.isRecompiled = true;
        target.isStub = false;

        Instruction j{};
        j.address = 0x4000;
        j.opcode = OPCODE_J;
        j.target = (0x5004u >> 2) & 0x3FFFFFFu;
        j.hasDelaySlot = true;
        j.raw = (OPCODE_J << 26) | (j.target & 0x3FFFFFFu);

        std::vector<Instruction> instructions{j, makeNop(0x4004)};
        std::vector<Function> functions{caller, target};
        std::vector<Section> sections = {
            {".text", 0x4000u, 0x2000u, 0u, true, false, false, true, nullptr}
        };

        CodeGenerator gen({}, sections);
        CodeGenerator::AnalysisResult analysis =
            gen.collectInternalBranchTargets(caller, instructions, &functions);

        t.IsTrue(analysis.externalEntryPoints.contains(0x5004u),
                 "cross-function jump into the middle of a function should become an external entry candidate");
    });

    tc.Run("control-flow analysis promotes JALR fallthrough as a resumable entry", [](TestCase &t) {
        Function func;
        func.name = "jalr_resume";
        func.start = 0x1200;
        func.end = 0x1218;
        func.isRecompiled = true;
        func.isStub = false;

        std::vector<Instruction> instructions;
        instructions.push_back(makeNop(0x1200));
        instructions.push_back(makeJalr(0x1204, 2, 31));
        instructions.push_back(makeNop(0x1208));
        instructions.push_back(makeNop(0x120C));
        instructions.push_back(makeJr(0x1210, 31));
        instructions.push_back(makeNop(0x1214));

        std::vector<Function> functions{func};
        std::vector<Section> sections = {
            {".text", 0x1200u, 0x100u, 0u, true, false, false, true, nullptr}
        };

        CodeGenerator gen({}, sections);
        CodeGenerator::AnalysisResult analysis =
            gen.collectInternalBranchTargets(func, instructions, &functions);

        t.IsTrue(analysis.resumeEntryPoints.contains(0x120Cu),
                 "JALR should mark its return/fallthrough pc as resumable");
        t.IsTrue(analysis.entryPoints.contains(0x120Cu),
                 "JALR resume pc should also be emitted as an internal label");
    });

    tc.Run("unresolved JR marks internal labels as indirect fallback resume entries", [](TestCase &t) {
        Function func;
        func.name = "unresolved_jr_fallback";
        func.start = 0x3100;
        func.end = 0x3120;
        func.isRecompiled = true;
        func.isStub = false;

        std::vector<Instruction> instructions{
            makeNop(0x3100),
            makeJr(0x3104, 8),
            makeNop(0x3108),
            makeNop(0x310C),
            makeNop(0x3110),
        };

        CodeGenerator gen({}, {});
        CodeGenerator::AnalysisResult analysis = gen.collectInternalBranchTargets(func, instructions);

        t.IsTrue(analysis.indirectFallbackEntryPoints.contains(0x310Cu),
                 "unresolved JR should register internal labels as resumable entries for the owning function");
        t.IsTrue(analysis.entryPoints.contains(0x310Cu),
                 "unresolved JR fallback targets should still emit labels in the owner");
        t.IsFalse(analysis.jumpTableTargets.contains(0x3104u),
                  "unresolved JR should not pretend it has a resolved local jump table");
    });

    tc.Run("unresolved JALR resumes after the call without promoting the function", [](TestCase &t) {
        Function func;
        func.name = "unresolved_jalr_fallback";
        func.start = 0x3200;
        func.end = 0x3220;
        func.isRecompiled = true;
        func.isStub = false;

        std::vector<Instruction> instructions{
            makeNop(0x3200),
            makeJalr(0x3204, 25, 31),
            makeNop(0x3208),
            makeNop(0x320C),
            makeNop(0x3210),
        };

        CodeGenerator gen({}, {});
        CodeGenerator::AnalysisResult analysis = gen.collectInternalBranchTargets(func, instructions);

        // JALR is a call: it returns past the delay slot, so 0x320C is the only
        // address in this function that has to be reachable from outside.
        t.IsTrue(analysis.resumeEntryPoints.contains(0x320Cu),
                 "unresolved JALR should mark its return pc as resumable");
        t.IsTrue(analysis.entryPoints.contains(0x320Cu),
                 "unresolved JALR resume pc should still emit a label in the owner");

        // Both sets feed the same owner resume-target list, so the return pc is
        // registered either way; what must not happen is the whole-function
        // promotion reserved for jumps that could land anywhere.
        t.IsFalse(analysis.indirectFallbackEntryPoints.contains(0x3210u),
                  "an indirect call must not promote unrelated instructions to entry points");
        t.IsFalse(analysis.indirectFallbackEntryPoints.contains(0x3200u),
                  "an indirect call must not promote the function start to a fallback entry");

        t.IsFalse(analysis.jumpTableTargets.contains(0x3204u),
                  "unresolved JALR should not pretend it has a resolved local jump table");
    });

    tc.Run("syscall marks the following instruction as a resume entry", [](TestCase &t) {
        // Shape of a real SDK syscall wrapper:
        //   addiu $v1, $zero, <num> ; syscall ; jr $ra ; <delay slot>
        // SetSyscall lets a guest install its own handler for a syscall number,
        // and the runtime then suspends the calling thread to run that handler
        // as a separate invocation. The parent thread's saved pc is the address
        // after the syscall, so the scheduler needs an entry point there to
        // resume it -- otherwise the thread is made dormant and silently dies.
        Function func;
        func.name = "syscall_wrapper";
        func.start = 0x4000;
        func.end = 0x4010;
        func.isRecompiled = true;
        func.isStub = false;

        std::vector<Instruction> instructions{
            makeAddiu(0x4000, 3, 0, 0x83),
            makeSyscall(0x4004),
            makeJr(0x4008, 31),
            makeNop(0x400C),
        };

        CodeGenerator gen({}, {});
        CodeGenerator::AnalysisResult analysis = gen.collectInternalBranchTargets(func, instructions);

        // +4, not +8: syscall has no delay slot.
        t.IsTrue(analysis.resumeEntryPoints.contains(0x4008u),
                 "syscall should mark the next instruction as resumable");
        t.IsTrue(analysis.entryPoints.contains(0x4008u),
                 "syscall resume pc should emit a label in the owner");
        t.IsFalse(analysis.resumeEntryPoints.contains(0x400Cu),
                  "syscall must not claim a delay slot it does not have");
    });

    tc.Run("resume entry targets emit a top-level pc switch in the owner wrapper", [](TestCase &t) {
        Function func;
        func.name = "resume_owner";
        func.start = 0x6000;
        func.end = 0x6010;
        func.isRecompiled = true;
        func.isStub = false;

        std::vector<Instruction> instructions{
            makeNop(0x6000),
            makeNop(0x6004),
            makeNop(0x6008),
            makeNop(0x600C)
        };

        CodeGenerator gen({}, {});
        gen.setResumeEntryTargets({{0x6000u, {0x6008u}}});

        std::string generated = gen.generateFunction(func, instructions, false);
        printGeneratedCode("resume entry targets emit a top-level pc switch in the owner wrapper", generated);

        t.IsTrue(generated.find("switch (ctx->pc)") != std::string::npos,
                 "owner wrapper should dispatch resumable pcs with a switch");
        t.IsTrue(generated.find("case 0x6008u: goto label_6008;") != std::string::npos,
                 "resume pc should jump directly to the internal label");
        t.IsTrue(generated.find("label_6008:") != std::string::npos,
                 "resume pc should force label emission for that instruction");
    });

    tc.Run("resume entry targets register to the owner wrapper", [](TestCase &t) {
        Function func;
        func.name = "resume_owner";
        func.start = 0x7000;
        func.end = 0x7010;
        func.isRecompiled = true;
        func.isStub = false;

        CodeGenerator gen({}, {});
        gen.setRenamedFunctions({{0x7000u, "resume_owner_0x7000"}});
        gen.setResumeEntryTargets({{0x7000u, {0x7008u, 0x700Cu}}});

        std::string registration = gen.generateFunctionRegistration({func}, {});
        printGeneratedCode("resume entry targets register to the owner wrapper", registration);

        t.IsTrue(registration.find("g_ps2RecompiledFunctionTable[2] = resume_owner_0x7000; // 0x7008") != std::string::npos,
                 "resume entry pc should register to the owner wrapper");
        t.IsTrue(registration.find("g_ps2RecompiledFunctionTable[3] = resume_owner_0x7000; // 0x700c") != std::string::npos,
                 "multiple resume pcs should register to the same owner wrapper");
    });

    tc.Run("external mid-function entry can register to the owner wrapper", [](TestCase &t) {
        Function caller;
        caller.name = "caller";
        caller.start = 0x4000;
        caller.end = 0x4008;
        caller.isRecompiled = true;
        caller.isStub = false;

        Function owner;
        owner.name = "owner";
        owner.start = 0x5000;
        owner.end = 0x5010;
        owner.isRecompiled = true;
        owner.isStub = false;

        Instruction j{};
        j.address = 0x4000;
        j.opcode = OPCODE_J;
        j.target = (0x5004u >> 2) & 0x3FFFFFFu;
        j.hasDelaySlot = true;
        j.raw = (OPCODE_J << 26) | (j.target & 0x3FFFFFFu);

        std::vector<Instruction> callerInstructions{j, makeNop(0x4004)};
        std::vector<Function> functions{caller, owner};
        std::vector<Section> sections = {
            {".text", 0x4000u, 0x2000u, 0u, true, false, false, true, nullptr}
        };

        CodeGenerator gen({}, sections);
        CodeGenerator::AnalysisResult analysis =
            gen.collectInternalBranchTargets(caller, callerInstructions, &functions);

        t.IsTrue(analysis.externalEntryPoints.contains(0x5004u),
                 "cross-function jump should identify the mid-function target as externally reachable");

        gen.setRenamedFunctions({{0x5000u, "owner_0x5000"}});
        gen.setResumeEntryTargets({{0x5000u, {0x5004u}}});

        std::string registration = gen.generateFunctionRegistration({owner}, {});
        printGeneratedCode("external mid-function entry can register to the owner wrapper", registration);

        t.IsTrue(registration.find("g_ps2RecompiledFunctionTable[1] = owner_0x5000; // 0x5004") != std::string::npos,
                 "mid-function external entry should register back to the owner wrapper");
    });

    tc.Run("branches outside function still set pc", [](TestCase &t) {
        Function func;
        func.name = "external_branch";
        func.start = 0x3000;
        func.end = 0x3020;
        func.isRecompiled = true;
        func.isStub = false;

        // Branch targets outside the function range
        std::vector<Instruction> instructions;
        instructions.push_back(makeBranch(0x3000, 4)); // target = 0x3014 (inside) -> make it outside by adjusting end? easier: set end smaller? Instead use large offset
        instructions.clear();
        Instruction br = makeBranch(0x3000, 0x100); // target far outside
        instructions.push_back(br);
        instructions.push_back(makeNop(0x3004)); // delay slot

        CodeGenerator gen({}, {});
        std::string generated = gen.generateFunction(func, instructions, false);
        printGeneratedCode("branches outside function still set pc", generated);

        t.IsTrue(generated.find("ctx->pc = 0x") != std::string::npos, "external branch should set ctx->pc");
        t.IsTrue(generated.find("goto label_") == std::string::npos, "external branch should not use goto");
    });

    tc.Run("jumps to known symbols call by name", [](TestCase &t) {
        Function func;
        func.name = "call_symbol";
        func.start = 0x4000;
        func.end = 0x4018;
        func.isRecompiled = true;
        func.isStub = false;

        Symbol targetSym;
        targetSym.name = "target_func";
        targetSym.address = 0x5000;
        targetSym.isFunction = true;

        Instruction j{};
        j.address = 0x4000;
        j.opcode = OPCODE_J;
        j.target = (targetSym.address >> 2) & 0x3FFFFFF;
        j.hasDelaySlot = true;
        j.raw = 0x08000000 | (j.target & 0x3FFFFFF);

        Instruction delay = makeNop(0x4004);

        std::vector<Instruction> instructions{j, delay, makeNop(0x4008)};

        CodeGenerator gen({targetSym}, {});
        std::string generated = gen.generateFunction(func, instructions, false);
        printGeneratedCode("jumps to known symbols call by name", generated);

        t.IsTrue(generated.find("target_func(rdram, ctx, runtime); return;") != std::string::npos,
                 "jump to known function should emit direct call");
    });

    tc.Run("jump to unknown target sets pc", [](TestCase &t) {
            Function func;
            func.name = "jump_unknown";
            func.start = 0x6000;
            func.end = 0x6010;
            func.isRecompiled = true;
            func.isStub = false;

            Instruction j{};
            j.address = 0x6000;
            j.opcode = OPCODE_J;
            j.target = 0x001234; // target = 0x00048d0
            j.hasDelaySlot = true;
            j.raw = (OPCODE_J << 26) | (j.target & 0x3FFFFFF);
            Instruction delay = makeNop(0x6004);

            std::vector<Instruction> instructions{j, delay};

            CodeGenerator gen({}, {});
            std::string generated = gen.generateFunction(func, instructions, false);
            printGeneratedCode("jump to unknown target sets pc", generated);

            t.IsTrue(generated.find("ctx->pc = 0x") != std::string::npos, "unknown jump target should set ctx->pc");
            t.IsTrue(generated.find("goto label_") == std::string::npos, "external jump should not use goto");
        });

        tc.Run("renamed function used in jump table", [](TestCase &t) {
            Function func;
            func.name = "jt_func";
            func.start = 0x7000;
            func.end = 0x7010;
            func.isRecompiled = true;
            func.isStub = false;

            JumpTableEntry entry;
            entry.index = 0;
            entry.target = 0x8000;
            std::vector<JumpTableEntry> entries{entry};

            Instruction inst{};
            inst.opcode = OPCODE_REGIMM;

            CodeGenerator gen({}, {});
            gen.setRenamedFunctions({{0x8000, "renamed_target"}});

            std::string sw = gen.generateJumpTableSwitch(inst, 0x0, entries);
            printGeneratedCode("renamed function used in jump table", sw);

        t.IsTrue(sw.find("renamed_target(rdram, ctx, runtime);") != std::string::npos,
                 "jump table should use renamed function name");
        });

        tc.Run("reserved identifiers are sanitized and used in calls", [](TestCase &t) {
            Function func;
            func.name = "__is_pointer";
            func.start = 0x9000;
            func.end = 0x9010;
            func.isRecompiled = true;
            func.isStub = false;

            Symbol targetSym;
            targetSym.name = "__is_pointer";
            targetSym.address = func.start;
            targetSym.isFunction = true;

            Instruction j{};
            j.address = 0x8000;
            j.opcode = OPCODE_J;
            j.target = (targetSym.address >> 2) & 0x3FFFFFF;
            j.hasDelaySlot = true;
            j.raw = (OPCODE_J << 26) | (j.target & 0x3FFFFFF);
            Instruction delay = makeNop(0x8004);

            std::vector<Instruction> instructions{j, delay};

            CodeGenerator gen({targetSym}, {});
            gen.setRenamedFunctions({{targetSym.address, "ps2___is_pointer"}});

            std::string generated = gen.generateFunction(func, instructions, false);
            printGeneratedCode("reserved identifiers are sanitized and used in calls", generated);

            t.IsTrue(generated.find("void ps2___is_pointer(") != std::string::npos,
                     "definition should use sanitized name");
            t.IsTrue(generated.find("ps2___is_pointer(rdram, ctx, runtime); return;") != std::string::npos,
                "call should use sanitized name but got: " + generated);
        });

        tc.Run("COP0 MFC0/MTC0 translate to COP0 register access", [](TestCase &t) {
            CodeGenerator gen({}, {});

            Instruction mfc0{};
            mfc0.opcode = OPCODE_COP0;
            mfc0.rs = COP0_MF;
            mfc0.rt = 5;
            mfc0.rd = COP0_REG_STATUS;

            std::string mfc0Code = gen.translateInstruction(mfc0);
            printGeneratedCode("COP0 MFC0/MTC0 translate to COP0 register access (MFC0)", mfc0Code);
            t.IsTrue(mfc0Code.find("SET_GPR_S32(ctx, 5") != std::string::npos, "MFC0 should write to rt");
            t.IsTrue(mfc0Code.find("ctx->cop0_status") != std::string::npos, "MFC0 STATUS should read cop0_status");
            t.IsTrue(mfc0Code.find("Unimplemented COP0 register") == std::string::npos, "MFC0 should not hit unimplemented COP0 register path");
            t.IsTrue(mfc0Code.find("Unhandled COP0") == std::string::npos, "MFC0 should not hit unhandled COP0 path");

            Instruction mtc0{};
            mtc0.opcode = OPCODE_COP0;
            mtc0.rs = COP0_MT;
            mtc0.rt = 7;
            mtc0.rd = COP0_REG_STATUS;

            std::string mtc0Code = gen.translateInstruction(mtc0);
            printGeneratedCode("COP0 MFC0/MTC0 translate to COP0 register access (MTC0)", mtc0Code);
            t.IsTrue(mtc0Code.find("ctx->cop0_status") != std::string::npos, "MTC0 STATUS should write cop0_status");
            t.IsTrue(mtc0Code.find("GPR_U32(ctx, 7)") != std::string::npos, "MTC0 should read from rt");
            t.IsTrue(mtc0Code.find("Unimplemented MTC0") == std::string::npos, "MTC0 should not hit unimplemented path");
            t.IsTrue(mtc0Code.find("Unhandled COP0") == std::string::npos, "MTC0 should not hit unhandled COP0 path");
        });

        tc.Run("FCR access uses CFC1/CTC1", [](TestCase &t) {
            CodeGenerator gen({}, {});

            Instruction cfc1{};
            cfc1.opcode = OPCODE_COP1;
            cfc1.rs = COP1_CF;
            cfc1.rt = 4;
            cfc1.rd = 31;

            std::string cfc1Code = gen.translateInstruction(cfc1);
            printGeneratedCode("FCR access uses CFC1/CTC1 (CFC1)", cfc1Code);
            t.IsTrue(cfc1Code.find("SET_GPR_U32(ctx, 4") != std::string::npos, "CFC1 should write to rt");
            t.IsTrue(cfc1Code.find("ctx->fcr31") != std::string::npos, "CFC1 FCR31 should read fcr31");
            t.IsTrue(cfc1Code.find("Unimplemented FCR") == std::string::npos, "CFC1 should not hit unimplemented FCR path");

            Instruction ctc1{};
            ctc1.opcode = OPCODE_COP1;
            ctc1.rs = COP1_CT;
            ctc1.rt = 4;
            ctc1.rd = 31;

            std::string ctc1Code = gen.translateInstruction(ctc1);
            printGeneratedCode("FCR access uses CFC1/CTC1 (CTC1)", ctc1Code);
            t.IsTrue(ctc1Code.find("ctx->fcr31 = GPR_U32(ctx, 4) & 0x0183FFFF") != std::string::npos,
                     "CTC1 FCR31 should mask and write fcr31");
            t.IsTrue(ctc1Code.find("ignored") == std::string::npos, "CTC1 FCR31 should not be ignored");
        });

        tc.Run("VU CFC2/CTC2 access VI registers directly", [](TestCase& t)
            {
                CodeGenerator gen({}, {});

                Instruction cfc2{};
                cfc2.opcode = OPCODE_COP2;
                cfc2.rs = COP2_CFC2;
                cfc2.rt = 2;
                cfc2.rd = 11;

                std::string cfc2Code = gen.translateInstruction(cfc2);
                printGeneratedCode("VU CFC2/CTC2 access VI registers directly (CFC2)", cfc2Code);

                t.IsTrue(cfc2Code.find("SET_GPR_U32(ctx, 2") != std::string::npos, "CFC2 should write to rt");

                t.IsTrue(cfc2Code.find("ctx->vi[11]") != std::string::npos, "CFC2 VI11 should read VI11");

                t.IsTrue(cfc2Code.find("vu0_cmsar1") == std::string::npos, "CFC2 VI11 must not read CMSAR1");

                t.IsTrue(cfc2Code.find("Unimplemented") == std::string::npos, "CFC2 VI11 should be implemented");

                Instruction ctc2{};
                ctc2.opcode = OPCODE_COP2;
                ctc2.rs = COP2_CTC2;
                ctc2.rt = 3;
                ctc2.rd = 4;

                std::string ctc2Code = gen.translateInstruction(ctc2);
                printGeneratedCode("VU CFC2/CTC2 access VI registers directly (CTC2)", ctc2Code);

                t.IsTrue(ctc2Code.find("ctx->vi[4]") != std::string::npos, "CTC2 VI4 should write VI4");
                t.IsTrue(ctc2Code.find("static_cast<uint16_t>(GPR_U32(ctx, 3))") != std::string::npos, "CTC2 VI4 should store the low 16 bits");
                t.IsTrue(ctc2Code.find("vu0_i") == std::string::npos, "CTC2 VI4 must not write the I register");
                t.IsTrue(ctc2Code.find("Unimplemented") == std::string::npos, "CTC2 VI4 should be implemented");
        });

        tc.Run("VU special control registers use hardware indices", [](TestCase& t)
            {
                CodeGenerator gen({}, {});

                Instruction cfc2{};
                cfc2.opcode = OPCODE_COP2;
                cfc2.rs = COP2_CFC2;
                cfc2.rt = 2;
                cfc2.rd = VU0_CR_STATUS;

                std::string cfc2Code = gen.translateInstruction(cfc2);
                printGeneratedCode("VU special control registers use hardware indices (STATUS)", cfc2Code);

                t.IsTrue(cfc2Code.find("SET_GPR_U32(ctx, 2") != std::string::npos,"CFC2 should write to rt");
                t.IsTrue(cfc2Code.find("ctx->vu0_status") != std::string::npos, "CFC2 STATUS should read vu0_status");
                t.IsTrue(cfc2Code.find("Unimplemented") == std::string::npos,"CFC2 STATUS should be implemented");

                Instruction ctc2{};
                ctc2.opcode = OPCODE_COP2;
                ctc2.rs = COP2_CTC2;
                ctc2.rt = 3;
                ctc2.rd = VU0_CR_FBRST;

                std::string ctc2Code = gen.translateInstruction(ctc2);
                printGeneratedCode("VU special control registers use hardware indices (FBRST)", ctc2Code);

                t.IsTrue(ctc2Code.find("ctx->vu0_fbrst") != std::string::npos, "CTC2 register 28 should write FBRST");
                t.IsTrue(ctc2Code.find("vu0_itop") == std::string::npos, "CTC2 register 28 must not write ITOP");
                t.IsTrue(ctc2Code.find("Unimplemented") == std::string::npos, "CTC2 FBRST should be implemented");
        });

        tc.Run("VU0 STATUS/MAC flags are emitted only in functions that read them", [](TestCase &t) {
            R5900Decoder decoder;
            Function func;
            func.name = "vu0_flags_reader";
            func.start = 0x13f670;
            func.end = 0x13f680;
            func.isRecompiled = true;

            const std::vector<Instruction> withCfc2 = {
                decoder.decodeInstruction(0x13f670, 0x48c08000u), // ctc2 STATUS from rt=0
                decoder.decodeInstruction(0x13f674, 0x4bca0e6cu), // vsub.xyz
                decoder.decodeInstruction(0x13f678, 0x4bc25e6cu), // vsub.xyz
                decoder.decodeInstruction(0x13f67c, 0x48428000u), // cfc2 STATUS
            };
            const std::vector<Instruction> withoutCfc2 = {
                withCfc2[0], withCfc2[1], withCfc2[2],
            };

            CodeGenerator gen({}, {});
            const std::string reader = gen.generateFunction(func, withCfc2, false);
            t.IsTrue(reader.find("__m128 res = ps2_vu0_sub(ctx, ctx->vu0_vf[1], ctx->vu0_vf[10], 0xEu);") != std::string::npos,
                     "VU0 op in a function that reads STATUS should update the flags");
            t.IsTrue(reader.find("(ctx->vu0_status & 0x3Fu) | (GPR_U32(ctx, 0) & 0xFC0u)") != std::string::npos,
                     "CTC2 STATUS should keep the live flags and write only the sticky bits");

            // Same generator, no CFC2: the flag state must not leak from the previous function.
            const std::string writer = gen.generateFunction(func, withoutCfc2, false);
            t.IsTrue(writer.find("ps2_vu0_") == std::string::npos,
                     "a function that does not read STATUS or MAC must not emit flag code");
            t.IsTrue(writer.find("__m128 res = PS2_VSUB(ctx->vu0_vf[1], ctx->vu0_vf[10]);") != std::string::npos,
                     "a function that does not read STATUS or MAC must keep the plain VSUB");

            // A function that reads only MAC (cfc2 vi17) must enable the flags as well.
            const std::vector<Instruction> macOnly = {
                decoder.decodeInstruction(0x13f670, 0x4bca0e6cu), // vsub.xyz
                decoder.decodeInstruction(0x13f674, 0x48428800u), // cfc2 MAC (vi17) from rt=2
            };
            const std::string macReader = gen.generateFunction(func, macOnly, false);
            t.IsTrue(macReader.find("__m128 res = ps2_vu0_sub(ctx, ctx->vu0_vf[1], ctx->vu0_vf[10], 0xEu);") != std::string::npos,
                     "a function that reads only MAC (cfc2 vi17) should emit VU0 flag updates");
        });

        tc.Run("VU0 macro ops add STATUS/MAC emulation only when enabled", [](TestCase &t) {
            using Translate = std::string (CodeGenerator::*)(const Instruction &);
            // Operands for rd=11 (vfs), rt=7 (vft), field 0. op is the FMAC op: 'A' add, 'S' sub,
            // 'M' mul. For product entries op is the accumulate stage that follows the product.
            struct Macro
            {
                const char *name;
                Translate translate;
                bool product;
                char op;
                std::string lhs;
                std::string rhs;
            };
            const std::string vs = "ctx->vu0_vf[11]";
            const std::string vt = "ctx->vu0_vf[7]";
            const std::string vtf = "_mm_shuffle_ps(ctx->vu0_vf[7], ctx->vu0_vf[7], _MM_SHUFFLE(0,0,0,0))";
            const std::string vq = "_mm_set1_ps(ctx->vu0_q)";
            const std::string vi = "_mm_set1_ps(ctx->vu0_i)";
            const std::string yzx = "fs_yzx";
            const std::string zxy = "ft_zxy";
            const std::vector<Macro> macros = {
                {"VADD field", &CodeGenerator::translateVU_VADD_Field, false, 'A', vs, vtf},
                {"VSUB field", &CodeGenerator::translateVU_VSUB_Field, false, 'S', vs, vtf},
                {"VMUL field", &CodeGenerator::translateVU_VMUL_Field, false, 'M', vs, vtf},
                {"VADD", &CodeGenerator::translateVU_VADD, false, 'A', vs, vt},
                {"VSUB", &CodeGenerator::translateVU_VSUB, false, 'S', vs, vt},
                {"VMUL", &CodeGenerator::translateVU_VMUL, false, 'M', vs, vt},
                {"VMULi", &CodeGenerator::translateVU_VMULi, false, 'M', vs, vi},
                {"VMULq", &CodeGenerator::translateVU_VMULq, false, 'M', vs, vq},
                {"VADDq", &CodeGenerator::translateVU_VADDq, false, 'A', vs, vq},
                {"VADDi", &CodeGenerator::translateVU_VADDi, false, 'A', vs, vi},
                {"VSUBi", &CodeGenerator::translateVU_VSUBi, false, 'S', vs, vi},
                {"VSUBq", &CodeGenerator::translateVU_VSUBq, false, 'S', vs, vq},
                {"VADDA field", &CodeGenerator::translateVU_VADDA_Field, false, 'A', vs, vtf},
                {"VSUBA field", &CodeGenerator::translateVU_VSUBA_Field, false, 'S', vs, vtf},
                {"VMULA field", &CodeGenerator::translateVU_VMULA_Field, false, 'M', vs, vtf},
                {"VADDA", &CodeGenerator::translateVU_VADDA, false, 'A', vs, vt},
                {"VADDAq", &CodeGenerator::translateVU_VADDAq, false, 'A', vs, vq},
                {"VADDAi", &CodeGenerator::translateVU_VADDAi, false, 'A', vs, vi},
                {"VSUBA", &CodeGenerator::translateVU_VSUBA, false, 'S', vs, vt},
                {"VSUBAq", &CodeGenerator::translateVU_VSUBAq, false, 'S', vs, vq},
                {"VSUBAi", &CodeGenerator::translateVU_VSUBAi, false, 'S', vs, vi},
                {"VMULA", &CodeGenerator::translateVU_VMULA, false, 'M', vs, vt},
                {"VMULAq", &CodeGenerator::translateVU_VMULAq, false, 'M', vs, vq},
                {"VMULAi", &CodeGenerator::translateVU_VMULAi, false, 'M', vs, vi},
                {"VOPMULA", &CodeGenerator::translateVU_VOPMULA, false, 'M', yzx, zxy},
                {"VMADD field", &CodeGenerator::translateVU_VMADD_Field, true, 'A', vs, vtf},
                {"VMSUB field", &CodeGenerator::translateVU_VMSUB_Field, true, 'S', vs, vtf},
                {"VMADD", &CodeGenerator::translateVU_VMADD, true, 'A', vs, vt},
                {"VMADDq", &CodeGenerator::translateVU_VMADDq, true, 'A', vs, vq},
                {"VMADDi", &CodeGenerator::translateVU_VMADDi, true, 'A', vs, vi},
                {"VMSUB", &CodeGenerator::translateVU_VMSUB, true, 'S', vs, vt},
                {"VMSUBq", &CodeGenerator::translateVU_VMSUBq, true, 'S', vs, vq},
                {"VMSUBi", &CodeGenerator::translateVU_VMSUBi, true, 'S', vs, vi},
                {"VOPMSUB", &CodeGenerator::translateVU_VOPMSUB, true, 'S', yzx, zxy},
                {"VMADDA field", &CodeGenerator::translateVU_VMADDA_Field, true, 'A', vs, vtf},
                {"VMSUBA field", &CodeGenerator::translateVU_VMSUBA_Field, true, 'S', vs, vtf},
                {"VMADDA", &CodeGenerator::translateVU_VMADDA, true, 'A', vs, vt},
                {"VMADDAq", &CodeGenerator::translateVU_VMADDAq, true, 'A', vs, vq},
                {"VMADDAi", &CodeGenerator::translateVU_VMADDAi, true, 'A', vs, vi},
                {"VMSUBA", &CodeGenerator::translateVU_VMSUBA, true, 'S', vs, vt},
                {"VMSUBAq", &CodeGenerator::translateVU_VMSUBAq, true, 'S', vs, vq},
                {"VMSUBAi", &CodeGenerator::translateVU_VMSUBAi, true, 'S', vs, vi},
            };
            const auto opName = [](char op) { return op == 'A' ? "add" : (op == 'S' ? "sub" : "mul"); };
            const auto plainName = [](char op) { return op == 'A' ? "PS2_VADD" : (op == 'S' ? "PS2_VSUB" : "PS2_VMUL"); };

            Instruction inst{};
            inst.rt = 7;
            inst.rd = 11;
            inst.sa = 3;
            inst.function = 0;
            inst.vectorInfo.vectorField = 0xE;

            CodeGenerator gen({}, {});
            gen.m_emitVu0Flags = true;
            for (const Macro &m : macros)
            {
                const std::string code = (gen.*m.translate)(inst);
                const std::string label = m.name;
                if (m.product)
                {
                    t.IsTrue(code.find("__m128 mul_res = ps2_vu0_product(ctx, " + m.lhs + ", " + m.rhs + ", 0xEu);") != std::string::npos,
                             (label + " should use the flagged product helper").c_str());
                    t.IsTrue(code.find(std::string("__m128 res = ps2_vu0_") + opName(m.op) + "(ctx, ctx->vu0_acc, mul_res, 0xEu);") != std::string::npos,
                             (label + " should accumulate with the flagged helper").c_str());
                }
                else
                {
                    t.IsTrue(code.find(std::string("__m128 res = ps2_vu0_") + opName(m.op) + "(ctx, " + m.lhs + ", " + m.rhs + ", 0xEu);") != std::string::npos,
                             (label + " should call the flagged helper").c_str());
                }
            }

            // Exact strings with flags enabled: the flagged helper replaces the expression in place.
            t.Equals(gen.translateVU_VADD(inst),
                     std::string("{ __m128 res = ps2_vu0_add(ctx, ctx->vu0_vf[11], ctx->vu0_vf[7], 0xEu); "
                                 "__m128i mask = _mm_set_epi32(0, -1, -1, -1); "
                                 "ctx->vu0_vf[3] = PS2_VBLEND(ctx->vu0_vf[3], res, _mm_castsi128_ps(mask)); }"),
                     "VADD should call the flagged add helper in place of PS2_VADD");
            t.Equals(gen.translateVU_VMADD(inst),
                     std::string("{ __m128 mul_res = ps2_vu0_product(ctx, ctx->vu0_vf[11], ctx->vu0_vf[7], 0xEu); "
                                 "__m128 res = ps2_vu0_add(ctx, ctx->vu0_acc, mul_res, 0xEu); "
                                 "__m128i mask = _mm_set_epi32(0, -1, -1, -1); "
                                 "ctx->vu0_vf[3] = _mm_blendv_ps(ctx->vu0_vf[3], res, _mm_castsi128_ps(mask)); }"),
                     "VMADD should use the flagged product for the multiply and the flagged add for the accumulate");

            t.Equals(gen.translateVU_VDIV(inst),
                     std::string("{ float fs = _mm_cvtss_f32(_mm_shuffle_ps(ctx->vu0_vf[11], ctx->vu0_vf[11], _MM_SHUFFLE(0,0,0,0))); "
                                 "float ft = _mm_cvtss_f32(_mm_shuffle_ps(ctx->vu0_vf[7], ctx->vu0_vf[7], _MM_SHUFFLE(0,0,0,0))); "
                                 "ctx->vu0_q = ps2_fpu_div_s(fs, ft, nullptr); "
                                 "ps2_vu0_update_div_flags(ctx, (ft == 0.0f) ? ((fs == 0.0f) ? 0x10u : 0x20u) : 0u); }"),
                     "VDIV should set I (0x10) for 0/0 and D (0x20) for x/0 when enabled");
            t.Equals(gen.translateVU_VSQRT(inst),
                     std::string("{ float ft = _mm_cvtss_f32(_mm_shuffle_ps(ctx->vu0_vf[7], ctx->vu0_vf[7], _MM_SHUFFLE(0,0,0,0))); "
                                 "ctx->vu0_q = ps2_fpu_sqrt_s(ft); "
                                 "ps2_vu0_update_div_flags(ctx, (ft < 0.0f) ? 0x10u : 0u); }"),
                     "VSQRT should update the divide flags when enabled");
            t.Equals(gen.translateVU_VRSQRT(inst),
                     std::string("{ float fs = _mm_cvtss_f32(_mm_shuffle_ps(ctx->vu0_vf[11], ctx->vu0_vf[11], _MM_SHUFFLE(0,0,0,0))); "
                                 "float ft = _mm_cvtss_f32(_mm_shuffle_ps(ctx->vu0_vf[7], ctx->vu0_vf[7], _MM_SHUFFLE(0,0,0,0))); "
                                 "ctx->vu0_q = ps2_fpu_rsqrt_s(fs, std::fabs(ft), nullptr); "
                                 "ps2_vu0_update_div_flags(ctx, (ft == 0.0f) ? ((fs == 0.0f) ? 0x10u : 0x20u) : ((ft < 0.0f) ? 0x10u : 0u)); }"),
                     "VRSQRT should update the divide flags when enabled");

            gen.m_emitVu0Flags = false;
            for (const Macro &m : macros)
            {
                const std::string code = (gen.*m.translate)(inst);
                const std::string label = m.name;
                if (m.product)
                {
                    t.IsTrue(code.find("__m128 mul_res = PS2_VMUL(" + m.lhs + ", " + m.rhs + ");") != std::string::npos,
                             (label + " should keep the plain product when disabled").c_str());
                    t.IsTrue(code.find(std::string("__m128 res = ") + plainName(m.op) + "(ctx->vu0_acc, mul_res);") != std::string::npos,
                             (label + " should keep the plain accumulate when disabled").c_str());
                }
                else
                {
                    t.IsTrue(code.find(std::string("__m128 res = ") + plainName(m.op) + "(" + m.lhs + ", " + m.rhs + ");") != std::string::npos,
                             (label + " should keep the plain expression when disabled").c_str());
                }
                t.IsTrue(code.find("ps2_vu0_") == std::string::npos,
                         (label + " must not emit flag code when disabled").c_str());
            }
            t.IsTrue(gen.translateVU_VDIV(inst).find("ps2_vu0_") == std::string::npos,
                     "VDIV must not emit flag code when disabled");
        });

        tc.Run("scalar logical immediates emit low64 operations", [](TestCase &t) {
            CodeGenerator gen({}, {});

            Instruction andi{};
            andi.opcode = OPCODE_ANDI;
            andi.rs = 4;
            andi.rt = 5;
            andi.immediate = 0xABCD;

            std::string andiCode = gen.translateInstruction(andi);
            t.IsTrue(andiCode.find("SET_GPR_U64(ctx, 5, GPR_U64(ctx, 4) & (uint64_t)(uint16_t)43981);") != std::string::npos,
                     "ANDI should use low64 scalar emission");
            t.IsTrue(andiCode.find("SET_GPR_VEC") == std::string::npos,
                     "ANDI should not use vector emission");

            Instruction ori{};
            ori.opcode = OPCODE_ORI;
            ori.rs = 6;
            ori.rt = 7;
            ori.immediate = 0x1234;

            std::string oriCode = gen.translateInstruction(ori);
            t.IsTrue(oriCode.find("SET_GPR_U64(ctx, 7, GPR_U64(ctx, 6) | (uint64_t)(uint16_t)4660);") != std::string::npos,
                     "ORI should use low64 scalar emission");
            t.IsTrue(oriCode.find("SET_GPR_VEC") == std::string::npos,
                     "ORI should not use vector emission");

            Instruction xori{};
            xori.opcode = OPCODE_XORI;
            xori.rs = 8;
            xori.rt = 9;
            xori.immediate = 0x00FF;

            std::string xoriCode = gen.translateInstruction(xori);
            t.IsTrue(xoriCode.find("SET_GPR_U64(ctx, 9, GPR_U64(ctx, 8) ^ (uint64_t)(uint16_t)255);") != std::string::npos,
                     "XORI should use low64 scalar emission");
            t.IsTrue(xoriCode.find("SET_GPR_VEC") == std::string::npos,
                     "XORI should not use vector emission");
        });

        tc.Run("scalar logical register ops emit low64 operations", [](TestCase &t) {
            CodeGenerator gen({}, {});

            Instruction andInst{};
            andInst.opcode = OPCODE_SPECIAL;
            andInst.function = SPECIAL_AND;
            andInst.rs = 2;
            andInst.rt = 3;
            andInst.rd = 1;

            std::string andCode = gen.translateInstruction(andInst);
            t.IsTrue(andCode.find("SET_GPR_U64(ctx, 1, GPR_U64(ctx, 2) & GPR_U64(ctx, 3));") != std::string::npos,
                     "AND should use low64 scalar emission");

            Instruction orInst{};
            orInst.opcode = OPCODE_SPECIAL;
            orInst.function = SPECIAL_OR;
            orInst.rs = 4;
            orInst.rt = 5;
            orInst.rd = 6;

            std::string orCode = gen.translateInstruction(orInst);
            t.IsTrue(orCode.find("SET_GPR_U64(ctx, 6, GPR_U64(ctx, 4) | GPR_U64(ctx, 5));") != std::string::npos,
                     "OR should use low64 scalar emission");

            Instruction xorInst{};
            xorInst.opcode = OPCODE_SPECIAL;
            xorInst.function = SPECIAL_XOR;
            xorInst.rs = 7;
            xorInst.rt = 8;
            xorInst.rd = 9;

            std::string xorCode = gen.translateInstruction(xorInst);
            t.IsTrue(xorCode.find("SET_GPR_U64(ctx, 9, GPR_U64(ctx, 7) ^ GPR_U64(ctx, 8));") != std::string::npos,
                     "XOR should use low64 scalar emission");

            Instruction norInst{};
            norInst.opcode = OPCODE_SPECIAL;
            norInst.function = SPECIAL_NOR;
            norInst.rs = 10;
            norInst.rt = 11;
            norInst.rd = 12;

            std::string norCode = gen.translateInstruction(norInst);
            t.IsTrue(norCode.find("SET_GPR_U64(ctx, 12, ~(GPR_U64(ctx, 10) | GPR_U64(ctx, 11)));") != std::string::npos,
                     "NOR should use low64 scalar emission");
            t.IsTrue(norCode.find("SET_GPR_VEC") == std::string::npos,
                     "SPECIAL logical ops should not use vector emission");
        });

        tc.Run("SC requires matching LL reservation address", [](TestCase &t) {
            CodeGenerator gen({}, {});

            Instruction sc{};
            sc.opcode = OPCODE_SC;
            sc.rs = 9;
            sc.rt = 10;
            sc.simmediate = static_cast<uint32_t>(static_cast<int16_t>(4));

            std::string out = gen.translateInstruction(sc);
            t.IsTrue(out.find("ctx->llbit && ctx->lladdr == addr") != std::string::npos,
                     "SC must require both llbit and matching lladdr");
            t.IsTrue(out.find("ctx->llbit = 0; ctx->lladdr = 0;") != std::string::npos,
                     "SC must clear reservation state after attempting the store");
        });

        tc.Run("QFSRV translation uses runtime helper macro", [](TestCase &t) {
            CodeGenerator gen({}, {});

            Instruction qfsrv{};
            qfsrv.isMMI = true;
            qfsrv.opcode = OPCODE_MMI;
            qfsrv.function = MMI_MMI1;
            qfsrv.sa = MMI1_QFSRV;
            qfsrv.rd = 3;
            qfsrv.rs = 4;
            qfsrv.rt = 5;

            std::string out = gen.translateInstruction(qfsrv);
            t.IsTrue(out.find("PS2_QFSRV(GPR_VEC(ctx, 4), GPR_VEC(ctx, 5), ctx->sa & 0x7F)") != std::string::npos,
                     "QFSRV should map to PS2_QFSRV with rs/rt ordering");
        });

        tc.Run("PCPYLD uses runtime helper macro", [](TestCase &t) {
            CodeGenerator gen({}, {});

            Instruction pcpyld{};
            pcpyld.isMMI = true;
            pcpyld.opcode = OPCODE_MMI;
            pcpyld.function = MMI_MMI2;
            pcpyld.sa = MMI2_PCPYLD;
            pcpyld.rd = 6;
            pcpyld.rs = 7;
            pcpyld.rt = 8;

            std::string pcpyldOut = gen.translateInstruction(pcpyld);
            t.IsTrue(pcpyldOut.find("PS2_PCPYLD(GPR_VEC(ctx, 7), GPR_VEC(ctx, 8))") != std::string::npos,
                     "PCPYLD should use PS2_PCPYLD helper");
        });

        tc.Run("Unary MMI permutations read their source from rt", [](TestCase &t) {
            CodeGenerator gen({}, {});

            struct UnaryMmiCase
            {
                const char *name;
                uint8_t function;
                uint8_t subfunction;
            };

            const std::vector<UnaryMmiCase> cases = {
                {"PEXEH", MMI_MMI2, MMI2_PEXEH},
                {"PREVH", MMI_MMI2, MMI2_PREVH},
                {"PEXEW", MMI_MMI2, MMI2_PEXEW},
                {"PROT3W", MMI_MMI2, MMI2_PROT3W},
                {"PEXCH", MMI_MMI3, MMI3_PEXCH},
                {"PCPYH", MMI_MMI3, MMI3_PCPYH},
                {"PEXCW", MMI_MMI3, MMI3_PEXCW},
            };

            for (const UnaryMmiCase &item : cases)
            {
                Instruction inst{};
                inst.isMMI = true;
                inst.opcode = OPCODE_MMI;
                inst.function = item.function;
                inst.sa = item.subfunction;
                inst.rd = 3;
                inst.rs = 4;
                inst.rt = 5;

                const std::string out = gen.translateInstruction(inst);
                t.IsTrue(out.find("GPR_VEC(ctx, 5)") != std::string::npos,
                         std::string(item.name) + " should read its source from rt");
                t.IsTrue(out.find("GPR_VEC(ctx, 4)") == std::string::npos,
                         std::string(item.name) + " should not read its source from rs");
            }
        });

        tc.Run("VU0 macro mappings cover all S1/S2 enums", [](TestCase &t) {
            const std::vector<std::string> candidates = {
                "ps2xRecomp/include/ps2recomp/instructions.h",
                "../ps2xRecomp/include/ps2recomp/instructions.h",
                "../../ps2xRecomp/include/ps2recomp/instructions.h"
            };

            std::string text = readFileFromCandidates(candidates);
            t.IsTrue(!text.empty(), "instructions.h should be readable from the test working directory");

            std::vector<uint32_t> s1 = parseEnumValues(text, "VU0_S1_");
            std::vector<uint32_t> s2 = parseEnumValues(text, "VU0_S2_");
            t.IsTrue(!s1.empty(), "VU0_S1 enum list should not be empty");
            t.IsTrue(!s2.empty(), "VU0_S2 enum list should not be empty");

            CodeGenerator gen({}, {});

            for (uint32_t value : s1)
            {
                Instruction inst;
                inst.opcode = OPCODE_COP2;
                inst.rs = COP2_CO; // format
                inst.rt = 2;
                inst.rd = 3;
                inst.function = value;
                inst.vectorInfo.vectorField = 0xF;

                std::string out = gen.translateInstruction(inst);
                std::ostringstream msg;
                msg << "VU0 S1 0x" << std::hex << value << " should be mapped";
                t.IsTrue(out.find("Unhandled VU0 Special1") == std::string::npos, msg.str().c_str());
            }

            for (uint32_t value : s2)
            {
                Instruction inst;
                inst.opcode = OPCODE_COP2;
                inst.rs = COP2_CO; // format
                inst.rt = 2;
                inst.rd = 3;
                inst.function = 0x3C; // force Special2 path
                inst.vectorInfo.vectorField = 0xF;

                uint32_t upper = (value >> 2) & 0x1F;
                uint32_t lower = value & 0x3;
                inst.raw = (upper << 6) | lower;

                std::string out = gen.translateInstruction(inst);
                std::ostringstream msg;
                msg << "VU0 S2 0x" << std::hex << value << " should be mapped";
                t.IsTrue(out.find("Unhandled VU0 Special2") == std::string::npos, msg.str().c_str());
            }
        });

        tc.Run("VU0 S1 uses fd/fs/ft fields (sa/rd/rt)", [](TestCase &t) {
            Instruction inst{};
            inst.opcode = OPCODE_COP2;
            inst.rs = COP2_CO | 0xB; // format + destination mask bits, not a VF register index
            inst.rt = 7;
            inst.rd = 11;
            inst.sa = 3;
            inst.function = VU0_S1_VADD;
            inst.vectorInfo.vectorField = 0xF;

            CodeGenerator gen({}, {});
            std::string out = gen.translateInstruction(inst);

            t.IsTrue(out.find("ctx->vu0_vf[11]") != std::string::npos, "S1 fs should come from rd");
            t.IsTrue(out.find("ctx->vu0_vf[7]") != std::string::npos, "S1 ft should come from rt");
            t.IsTrue(out.find("ctx->vu0_vf[3]") != std::string::npos, "S1 fd should come from sa");
            t.IsTrue(out.find("ctx->vu0_vf[27]") == std::string::npos, "S1 must not use rs(format) as register index");
        });

        tc.Run("VU0 S1 q/i forms keep mask and use sa as destination", [](TestCase &t) {
            Instruction inst{};
            inst.opcode = OPCODE_COP2;
            inst.rs = COP2_CO | 0x9; // format + destination mask bits
            inst.rt = 5;
            inst.rd = 13;
            inst.sa = 4;
            inst.function = VU0_S1_VADDq;
            inst.vectorInfo.vectorField = 0x9;

            CodeGenerator gen({}, {});
            std::string out = gen.translateInstruction(inst);

            t.IsTrue(out.find("_mm_blendv_ps") != std::string::npos, "S1 q/i form should honor destination mask");
            t.IsTrue(out.find("ctx->vu0_vf[13]") != std::string::npos, "S1 q/i source should come from rd");
            t.IsTrue(out.find("ctx->vu0_vf[4]") != std::string::npos, "S1 q/i destination should come from sa");
            t.IsTrue(out.find("ctx->vu0_vf[25]") == std::string::npos, "S1 q/i must not use rs(format) as register index");
        });

        tc.Run("VU0 destination MADD and MSUB forms preserve ACC", [](TestCase &t) {
            Instruction inst{};
            inst.rt = 7;
            inst.rd = 11;
            inst.sa = 3;
            inst.function = 0;
            inst.vectorInfo.vectorField = 0xE;

            CodeGenerator gen({}, {});
            const std::vector<std::pair<const char *, std::string>> emitted = {
                {"MADD field", gen.translateVU_VMADD_Field(inst)},
                {"MADD", gen.translateVU_VMADD(inst)},
                {"MADDq", gen.translateVU_VMADDq(inst)},
                {"MADDi", gen.translateVU_VMADDi(inst)},
                {"MSUB field", gen.translateVU_VMSUB_Field(inst)},
                {"MSUB", gen.translateVU_VMSUB(inst)},
                {"MSUBq", gen.translateVU_VMSUBq(inst)},
                {"MSUBi", gen.translateVU_VMSUBi(inst)},
                {"OPMSUB", gen.translateVU_VOPMSUB(inst)},
            };

            for (const auto &[name, code] : emitted)
            {
                const std::string message =
                    std::string(name) + " writes VF and must not overwrite ACC";
                t.IsTrue(code.find("ctx->vu0_acc = res") == std::string::npos,
                         message.c_str());
                t.IsTrue(code.find("PS2_VADD(ctx->vu0_acc") != std::string::npos ||
                             code.find("PS2_VSUB(ctx->vu0_acc") != std::string::npos,
                         (std::string(name) + " must still read ACC").c_str());
            }

            const std::string madda = gen.translateVU_VMADDA(inst);
            t.IsTrue(madda.find("ctx->vu0_acc =") != std::string::npos,
                     "MADDA must continue writing ACC");
        });

        tc.Run("VU0 OPMULA and OPMSUB use cross-product lane permutations", [](TestCase &t) {
            Instruction inst{};
            inst.rt = 7;
            inst.rd = 11;
            inst.sa = 3;
            inst.vectorInfo.vectorField = 0xE;

            CodeGenerator gen({}, {});
            const std::string opmula = gen.translateVU_VOPMULA(inst);
            const std::string opmsub = gen.translateVU_VOPMSUB(inst);

            for (const std::string *code : {&opmula, &opmsub})
            {
                t.IsTrue(code->find("_MM_SHUFFLE(3,0,2,1)") != std::string::npos,
                         "OPM source Fs must be permuted to y,z,x");
                t.IsTrue(code->find("_MM_SHUFFLE(3,1,0,2)") != std::string::npos,
                         "OPM source Ft must be permuted to z,x,y");
                t.IsTrue(code->find("PS2_VMUL(fs_yzx, ft_zxy)") != std::string::npos,
                         "OPM product must use the permuted operands");
            }

            t.IsTrue(opmula.find("ctx->vu0_acc =") != std::string::npos,
                     "OPMULA must write the permuted product to ACC");
            t.IsTrue(opmsub.find("ctx->vu0_acc = res") == std::string::npos,
                     "OPMSUB must preserve ACC after producing the cross product");
        });

        tc.Run("VU0 S2 vector ops use rd as source and rt as destination", [](TestCase &t) {
            Instruction inst{};
            inst.opcode = OPCODE_COP2;
            inst.rs = COP2_CO | 0x6; // format + destination mask bits
            inst.rt = 8;
            inst.rd = 12;
            inst.function = 0x3C; // force Special2 path
            inst.vectorInfo.vectorField = 0xF;

            uint32_t upper = (VU0_S2_VABS >> 2) & 0x1F;
            uint32_t lower = VU0_S2_VABS & 0x3;
            inst.raw = (upper << 6) | lower;

            CodeGenerator gen({}, {});
            std::string out = gen.translateInstruction(inst);

            t.IsTrue(out.find("ctx->vu0_vf[12]") != std::string::npos, "S2 source VF should come from rd");
            t.IsTrue(out.find("ctx->vu0_vf[8]") != std::string::npos, "S2 destination VF should come from rt");
            t.IsTrue(out.find("ctx->vu0_vf[22]") == std::string::npos, "S2 must not use rs(format) as register index");
        });

        tc.Run("VU0 S2 VI memory ops use rd as VI base register", [](TestCase &t) {
            Instruction inst{};
            inst.opcode = OPCODE_COP2;
            inst.rs = COP2_CO | 0x4; // format + destination mask bits
            inst.rt = 6;
            inst.rd = 14;
            inst.function = 0x3C; // force Special2 path
            inst.vectorInfo.vectorField = 0xF;

            uint32_t upper = (VU0_S2_VLQI >> 2) & 0x1F;
            uint32_t lower = VU0_S2_VLQI & 0x3;
            inst.raw = (upper << 6) | lower;

            CodeGenerator gen({}, {});
            std::string out = gen.translateInstruction(inst);

            t.IsTrue(out.find("ctx->vi[14]") != std::string::npos, "S2 VLQI base VI should come from rd");
            t.IsTrue(out.find("ctx->vu0_vf[6]") != std::string::npos, "S2 VLQI destination VF should come from rt");
            t.IsTrue(out.find("ctx->vi[20]") == std::string::npos, "S2 VLQI must not use rs(format) as VI index");
        });

        tc.Run("JAL to known function emits call and check", [](TestCase &t) {
            Function func;
            func.name = "jal_test";
            func.start = 0xA000;
            func.end = 0xA020;
            func.isRecompiled = true;
            func.isStub = false;

            Symbol targetSym;
            targetSym.name = "some_func";
            targetSym.address = 0xB000;
            targetSym.isFunction = true;

            // 0xA000: JAL 0xB000
            // 0xA004: NOP (delay slot)
            Instruction jal = makeJal(0xA000, 0xB000);
            Instruction delay = makeNop(0xA004);
            
            CodeGenerator gen({targetSym}, {});
            std::string generated = gen.generateFunction(func, {jal, delay}, false);
            printGeneratedCode("JAL to known function emits call and check", generated);

            // Expect:
            // SET_GPR_U32(ctx, 31, 0xA008u);
            // ctx->pc = 0xA004u;
            // ... delay slot ...
            // runtime->dispatchGuestBranch(..., DirectCall, "JAL")

            t.IsTrue(generated.find("SET_GPR_U32(ctx, 31, 0xA008u);") != std::string::npos, "JAL should set RA");
            t.IsTrue(generated.find("runtime->dispatchGuestBranch(rdram, ctx, 0xB000u") != std::string::npos,
                     "JAL should dispatch through the runtime branch helper");
            t.IsTrue(generated.find("PS2Runtime::GuestBranchKind::DirectCall") != std::string::npos,
                     "JAL should identify itself as a direct call");
            t.IsTrue(generated.find("0xA000u, 0xA008u") != std::string::npos,
                     "JAL should pass call-site and fallthrough PCs to the runtime helper");
        });

        tc.Run("JAL to a resolved syscall publishes fallthrough before the handler", [](TestCase &t) {
            Function func;
            func.name = "jal_syscall_resume";
            func.start = 0xA040;
            func.end = 0xA048;
            func.isRecompiled = true;

            Symbol target;
            target.name = "GetThreadId";
            target.address = 0xB040;
            target.isFunction = true;

            CodeGenerator gen({target}, {});
            gen.setRelocationCallNames({{0xA040u, "GetThreadId"}});
            const std::string generated = gen.generateFunction(
                func, {makeJal(0xA040, 0xB040), makeNop(0xA044)}, false);
            const size_t continuation = generated.find("ctx->pc = 0xA048u;");
            const size_t handler = generated.find("ps2_syscalls::GetThreadId(rdram, ctx, runtime);");

            t.IsTrue(continuation != std::string::npos,
                     "a resolved HLE JAL should publish its fallthrough PC");
            t.IsTrue(handler != std::string::npos,
                     "the resolved syscall handler should still be called directly");
            t.IsTrue(continuation < handler,
                     "the fallthrough must be restart-safe before a blocking HLE handler runs");
            t.IsTrue(generated.find("__entryPc") == std::string::npos,
                     "resolved HLE calls must not retain the unchanged-PC compatibility guard");
        });

        tc.Run("trailing JAL without decoded delay slot still emits call flow", [](TestCase &t) {
            Function func;
            func.name = "jal_truncated";
            func.start = 0xA100;
            func.end = 0xA108;
            func.isRecompiled = true;
            func.isStub = false;

            Symbol targetSym;
            targetSym.name = "some_func";
            targetSym.address = 0xB000;
            targetSym.isFunction = true;

            Instruction jal = makeJal(0xA100, 0xB000);

            CodeGenerator gen({targetSym}, {});
            std::string generated = gen.generateFunction(func, {jal}, false);
            printGeneratedCode("trailing JAL without decoded delay slot still emits call flow", generated);

            t.IsTrue(generated.find("SET_GPR_U32(ctx, 31, 0xA108u);") != std::string::npos,
                     "truncated trailing JAL should still set RA");
            t.IsTrue(generated.find("runtime->dispatchGuestBranch(rdram, ctx, 0xB000u") != std::string::npos,
                     "truncated trailing JAL should still emit the call dispatch");
            t.IsTrue(generated.find("0xA100u, 0xA108u") != std::string::npos,
                     "truncated trailing JAL should still pass the fallthrough to runtime dispatch");
            t.IsTrue(generated.find("// JAL 0xB000 - Handled by branch logic") == std::string::npos,
                     "truncated trailing JAL must not degrade to comment-only output");
        });

        tc.Run("JAL to internal target becomes goto", [](TestCase &t) {
            Function func;
            func.name = "jal_internal";
            func.start = 0xC000;
            func.end = 0xC020;
            func.isRecompiled = true;
            func.isStub = false;

            // 0xC000: JAL 0xC010
            // 0xC004: NOP
            // ...
            // 0xC010: NOP
            Instruction jal = makeJal(0xC000, 0xC010);
            Instruction delay = makeNop(0xC004);
            Instruction targetInst = makeNop(0xC010);

            CodeGenerator gen({}, {});
            std::string generated = gen.generateFunction(func, {jal, delay, targetInst}, false);
            printGeneratedCode("JAL to internal target becomes goto", generated);

            t.IsTrue(generated.find("SET_GPR_U32(ctx, 31, 0xC008u);") != std::string::npos, "Internal JAL should set RA");
            t.IsTrue(generated.find("goto label_c010;") != std::string::npos, "Internal JAL should use goto");
        });

        tc.Run("backward internal JAL stays inline and does not return to dispatcher", [](TestCase &t) {
            Function func;
            func.name = "jal_internal_backward";
            func.start = 0xC100;
            func.end = 0xC120;
            func.isRecompiled = true;
            func.isStub = false;

            Instruction loopHead = makeNop(0xC100);
            Instruction backwardJal = makeJal(0xC108, 0xC100);
            Instruction delay = makeNop(0xC10C);

            CodeGenerator gen({}, {});
            std::string generated = gen.generateFunction(func, {loopHead, backwardJal, delay}, false);
            printGeneratedCode("backward internal JAL stays inline and does not return to dispatcher", generated);

            t.IsTrue(generated.find("SET_GPR_U32(ctx, 31, 0xC110u);") != std::string::npos,
                     "backward internal JAL should still set RA");
            t.IsTrue(generated.find("goto label_c100;") != std::string::npos,
                     "backward internal JAL should still re-enter the internal target directly");
            t.IsTrue(generated.find("if (runtime->shouldPreemptGuestExecution())") == std::string::npos,
                     "backward internal JAL should not expose a mid-call dispatcher return");
        });

        tc.Run("JALR emits indirect call", [](TestCase &t) {
            Function func;
            func.name = "jalr_test";
            func.start = 0xD000;
            func.end = 0xD020;
            func.isRecompiled = true;
            func.isStub = false;

            // 0xD000: JALR $4, $31 (call addr in $4, link to $31)
            // 0xD004: NOP
            Instruction jalr = makeJalr(0xD000, 4, 31);
            Instruction delay = makeNop(0xD004);

            CodeGenerator gen({}, {});
            std::string generated = gen.generateFunction(func, {jalr, delay}, false);
            printGeneratedCode("JALR emits indirect call", generated);

            t.IsTrue(generated.find("const uint32_t jumpTarget = GPR_U32(ctx, 4);") != std::string::npos, "JALR should read target from RS");
            t.IsTrue(generated.find("SET_GPR_U32(ctx, 31, 0xD008u);") != std::string::npos, "JALR should set link register");
            t.IsTrue(generated.find("runtime->dispatchGuestBranch(rdram, ctx, jumpTarget") != std::string::npos, "JALR should dispatch through runtime branch helper");
            t.IsTrue(generated.find("PS2Runtime::GuestBranchKind::IndirectCall") != std::string::npos,
                     "JALR should identify itself as an indirect call");
            t.IsTrue(generated.find("0xD000u, 0xD008u") != std::string::npos,
                     "JALR should pass call-site and fallthrough PCs to the runtime helper");
            t.IsFalse(generated.find("jumpTarget == 0u") != std::string::npos,
                      "JALR must not silently turn target 0 into a successful call return");
        }); 

        tc.Run("backward BEQ returns to the dispatcher through a resumable loop head", [](TestCase &t) {
            Function func;
            func.name = "backward_branch";
            func.start = 0x1100;
            func.end = 0x1120;
            func.isRecompiled = true;
            func.isStub = false;

            // 0x1100: nop
            // 0x1104: nop (loop head)
            // 0x1108: beq $1,$1, target 0x1104 (offset = -2 words)
            // 0x110c: nop (delay)
            std::vector<Instruction> instructions;
            instructions.push_back(makeNop(0x1100));
            instructions.push_back(makeNop(0x1104));

            Instruction br = makeBranch(0x1108, 0);
            br.simmediate = static_cast<uint32_t>(static_cast<int16_t>(-2));
            instructions.push_back(br);

            instructions.push_back(makeNop(0x110c));
            instructions.push_back(makeNop(0x1110));

            CodeGenerator gen({}, {});
            CodeGenerator::AnalysisResult analysis = gen.collectInternalBranchTargets(func, instructions);
            t.IsTrue(analysis.resumeEntryPoints.contains(0x1104u),
                     "mid-function backward loop head should be resumable so preemption can return to the dispatcher");

            std::string generated = gen.generateFunction(func, instructions, false);
            printGeneratedCode("backward BEQ returns to the dispatcher through a resumable loop head", generated);

            t.IsTrue(generated.find("label_1104:") != std::string::npos, "target should emit a label");
            t.IsTrue(generated.find("switch (ctx->pc)") != std::string::npos,
                     "resumable backward loop heads should emit a wrapper resume switch");
            t.IsTrue(generated.find("case 0x1104u: goto label_1104;") != std::string::npos,
                     "mid-function backward loop head should be re-enterable after returning to the dispatcher");
            t.IsTrue(generated.find("ctx->pc = 0x1104u;") != std::string::npos,
                     "backward internal branch should preserve the loop target in ctx->pc");
            t.IsTrue(generated.find("if (runtime->eeCheckpointDue()) {") != std::string::npos,
                     "backward internal branch should consult the EE event checkpoint before re-entering the loop");
            t.IsTrue(generated.find("return;") != std::string::npos,
                     "backward internal branch should return to the dispatcher when the runtime preemption policy requests it");
            t.IsTrue(generated.find("runtime->cooperativeGuestYield();") == std::string::npos,
                     "backward internal branch should no longer emit an unconditional cooperative-yield call");
            t.IsTrue(generated.find("goto label_1104;") != std::string::npos,
                     "backward internal branch should still re-enter the in-function label when it keeps the current slice");
        });

        tc.Run("branch-likely places delay slot only in taken path", [](TestCase &t) {
            Function func;
            func.name = "branch_likely";
            func.start = 0x1200;
            func.end = 0x1220;
            func.isRecompiled = true;
            func.isStub = false;

            Instruction br{};
            br.address = 0x1200;
            br.opcode = OPCODE_BEQL;   // likely
            br.rs = 1;
            br.rt = 2;
            br.simmediate = 1;         // target = 0x1208
            br.isBranch = true;
            br.hasDelaySlot = true;
            br.raw = 0;  

            Instruction delay{};
            delay.address = 0x1204;
            delay.opcode = OPCODE_ADDIU;
            delay.rs = 0;
            delay.rt = 7;              // make it non-nop so translation is distinctive
            delay.simmediate = 123;
            delay.raw = 0;

            Instruction target = makeNop(0x1208);

            CodeGenerator gen({}, {});
            std::string generated = gen.generateFunction(func, { br, delay, target }, false);
            printGeneratedCode("branch-likely places delay slot only in taken path", generated);
 
            t.IsTrue(generated.find("SET_GPR_S32(ctx, 7,") != std::string::npos, "delay slot should be translated");
            t.IsTrue(generated.find("if (branch_taken_0x1200)") != std::string::npos, "should generate branch_taken variable and if for likely branch");
        });

        tc.Run("JR $31 returns through dynamic target without broad local switch", [](TestCase &t) {
            Function func;
            func.name = "jr_ra_return";
            func.start = 0x1300;
            func.end = 0x1340;
            func.isRecompiled = true;
            func.isStub = false;

            // Create an internal JAL with an explicit instruction at returnAddr (0x1308).
            Instruction jal = makeJal(0x1300, 0x1310);
            Instruction jalDelay = makeNop(0x1304);
            Instruction atReturn = makeNop(0x1308);
            Instruction atTarget = makeNop(0x1310);

            // JR $31 at 0x1314 with delay slot at 0x1318
            Instruction jr = makeJr(0x1314, 31);
            Instruction jrDelay = makeNop(0x1318);

            CodeGenerator gen({}, {});
            std::string generated = gen.generateFunction(func, { jal, jalDelay, atReturn, atTarget, jr, jrDelay }, false);
            printGeneratedCode("JR $31 returns through dynamic target without broad local switch", generated);

            t.IsTrue(generated.find("const uint32_t jumpTarget = GPR_U32(ctx, 31);") != std::string::npos,
                     "JR $31 should still read the dynamic return target");
            t.IsFalse(generated.find("switch (jumpTarget)") != std::string::npos,
                      "JR $31 should not emit a broad local switch over internal labels");
            t.IsTrue(generated.find("label_1308:") != std::string::npos,
                     "internal JAL return address should still be emitted as a label");
            t.IsTrue(generated.find("        return;") != std::string::npos,
                     "JR $31 should return to the dispatcher/runtime after setting ctx->pc");
            t.IsTrue(generated.find("PS2Runtime::GuestBranchKind::Return") != std::string::npos,
                     "JR $31 should use the Return branch kind for precise diagnostics");
            t.IsTrue(generated.find("\"JR $ra\"") != std::string::npos,
                     "JR $31 should pass a return-specific debug name");
        });

        tc.Run("trailing JR $31 without decoded delay slot still emits return flow", [](TestCase &t) {
            Function func;
            func.name = "jr_ra_truncated";
            func.start = 0x1500;
            func.end = 0x1540;
            func.isRecompiled = true;
            func.isStub = false;

            Instruction jal = makeJal(0x1500, 0x1510);
            Instruction jalDelay = makeNop(0x1504);
            Instruction atReturn = makeNop(0x1508);
            Instruction atTarget = makeNop(0x1510);
            Instruction jr = makeJr(0x1514, 31);

            CodeGenerator gen({}, {});
            std::string generated = gen.generateFunction(func, {jal, jalDelay, atReturn, atTarget, jr}, false);
            printGeneratedCode("trailing JR $31 without decoded delay slot still emits return flow", generated);

            t.IsTrue(generated.find("const uint32_t jumpTarget = GPR_U32(ctx, 31);") != std::string::npos,
                     "truncated trailing JR should still read the return target");
            t.IsFalse(generated.find("switch (jumpTarget)") != std::string::npos,
                      "truncated trailing JR should not emit a broad local return-target switch");
            t.IsTrue(generated.find("label_1508:") != std::string::npos,
                     "truncated trailing JR should still include the internal return label");
            t.IsTrue(generated.find("// JR $31 - Handled by branch logic") == std::string::npos,
                     "truncated trailing JR must not degrade to comment-only output");
            t.IsTrue(generated.find("PS2Runtime::GuestBranchKind::Return") != std::string::npos,
                     "truncated JR $31 should still use return diagnostics");
        });

        tc.Run("unresolved JR non-RA uses dispatcher resume entries without broad local switch", [](TestCase &t) {
            Function func;
            func.name = "jr_non_ra_dispatcher_resume";
            func.start = 0x1400;
            func.end = 0x1420;
            func.isRecompiled = true;
            func.isStub = false;

            // 0x1400: nop
            // 0x1404: jr $16 (register jump)
            // 0x1408: nop (delay slot)
            // 0x140c: nop
            Instruction i0 = makeNop(0x1400);
            Instruction jr = makeJr(0x1404, 16);
            Instruction delay = makeNop(0x1408);
            Instruction i3 = makeNop(0x140c);

            CodeGenerator gen({}, {});
            CodeGenerator::AnalysisResult analysis = gen.collectInternalBranchTargets(func, {i0, jr, delay, i3});
            gen.setResumeEntryTargets({{func.start, std::vector<uint32_t>(
                                                        analysis.indirectFallbackEntryPoints.begin(),
                                                        analysis.indirectFallbackEntryPoints.end())}});
            std::string generated = gen.generateFunction(func, {i0, jr, delay, i3}, false);
            printGeneratedCode("unresolved JR non-RA uses dispatcher resume entries without broad local switch", generated);

            t.IsFalse(generated.find("switch (jumpTarget)") != std::string::npos,
                      "unresolved JR via non-RA register should not emit a broad local switch over internal labels");
            t.IsTrue(generated.find("switch (ctx->pc)") != std::string::npos,
                     "JR fallback labels should be promoted to dispatcher resume sites");
            t.IsTrue(generated.find("case 0x140cu: goto label_140c;") != std::string::npos,
                     "owner resume switch should include internal fallback labels");
            t.IsTrue(generated.find("ctx->pc = jumpTarget;") != std::string::npos,
                     "unresolved JR should hand the dynamic target back through ctx->pc");
            t.IsTrue(generated.find("PS2Runtime::GuestBranchKind::IndirectJump") != std::string::npos,
                     "unresolved non-RA JR should use indirect-jump diagnostics");
        });

        tc.Run("configured jump table addresses drive JR dispatch targets", [](TestCase &t) {
            Function func;
            func.name = "jr_configured_jump_table";
            func.start = 0x1600;
            func.end = 0x1640;
            func.isRecompiled = true;
            func.isStub = false;

            constexpr uint32_t tableAddress = 0x00200000u;

            Instruction lui{};
            lui.address = 0x1600;
            lui.opcode = OPCODE_LUI;
            lui.rt = 9;
            lui.immediate = static_cast<uint16_t>((tableAddress >> 16) & 0xFFFFu);

            Instruction addiu{};
            addiu.address = 0x1604;
            addiu.opcode = OPCODE_ADDIU;
            addiu.rs = 9;
            addiu.rt = 9;
            addiu.immediate = static_cast<uint16_t>(tableAddress & 0xFFFFu);
            addiu.simmediate = addiu.immediate;

            Instruction sll{};
            sll.address = 0x1608;
            sll.opcode = OPCODE_SPECIAL;
            sll.function = SPECIAL_SLL;
            sll.rd = 8;
            sll.rt = 4;
            sll.sa = 2;

            Instruction addu{};
            addu.address = 0x160C;
            addu.opcode = OPCODE_SPECIAL;
            addu.function = SPECIAL_ADDU;
            addu.rs = 9;
            addu.rt = 8;
            addu.rd = 9;

            Instruction lw{};
            lw.address = 0x1610;
            lw.opcode = OPCODE_LW;
            lw.rs = 9;
            lw.rt = 10;
            lw.immediate = 0;
            lw.simmediate = 0;

            Instruction jr = makeJr(0x1614, 10);
            Instruction jrDelay = makeNop(0x1618);
            Instruction target0 = makeNop(0x1620);
            Instruction target1 = makeNop(0x1630);

            JumpTable configured{};
            configured.address = tableAddress;
            configured.entries.push_back({0u, 0x1620u});
            configured.entries.push_back({1u, 0x1630u});

            CodeGenerator gen({}, {});
            gen.setConfiguredJumpTables({configured});
            CodeGenerator::AnalysisResult analysis = gen.collectInternalBranchTargets(
                func,
                {lui, addiu, sll, addu, lw, jr, jrDelay, target0, target1});

            t.IsTrue(analysis.jumpTableTargets.contains(0x1614u),
                     "configured JR table should be tracked as a resolved local jump table");
            t.IsFalse(analysis.resumeEntryPoints.contains(0x1620u),
                      "configured JR table targets should stay in-function dispatch labels");
            t.IsFalse(analysis.resumeEntryPoints.contains(0x1630u),
                      "configured JR table targets should not become dispatcher resume sites");

            std::string generated = gen.generateFunction(
                func,
                {lui, addiu, sll, addu, lw, jr, jrDelay, target0, target1},
                false);
            printGeneratedCode("configured jump table addresses drive JR dispatch targets", generated);

            t.IsTrue(generated.find("switch (jumpTarget)") != std::string::npos,
                     "JR should emit a switch");
            t.IsTrue(generated.find("case 0x1620u: goto label_1620;") != std::string::npos,
                     "configured table target 0x1620 should be emitted");
            t.IsTrue(generated.find("case 0x1630u: goto label_1630;") != std::string::npos,
                     "configured table target 0x1630 should be emitted");
            t.IsTrue(generated.find("switch (ctx->pc)") == std::string::npos,
                     "configured JR table labels should not emit a top-level dispatcher resume switch");
            t.IsTrue(generated.find("case 0x1600u: goto label_1600;") == std::string::npos,
                     "configured table should avoid broad JR fallback labels");
        });

        tc.Run("unresolved JALR uses runtime dispatch without broad local switch", [](TestCase &t) {
            Function func;
            func.name = "jalr_runtime_fallback";
            func.start = 0x1500;
            func.end = 0x1530;
            func.isRecompiled = true;
            func.isStub = false;

            // A call-like setup so there are multiple in-function labels available.
            Instruction jal = makeJal(0x1500, 0x1510);
            Instruction jalDelay = makeNop(0x1504);
            Instruction atReturn = makeNop(0x1508);
            Instruction atTarget = makeNop(0x1510);
            Instruction jalr = makeJalr(0x1514, 4, 31);
            Instruction jalrDelay = makeNop(0x1518);

            CodeGenerator gen({}, {});
            std::string generated = gen.generateFunction(func, {jal, jalDelay, atReturn, atTarget, jalr, jalrDelay}, false);
            printGeneratedCode("unresolved JALR uses runtime dispatch without broad local switch", generated);

            t.IsFalse(generated.find("switch (jumpTarget)") != std::string::npos,
                      "unresolved JALR should not emit a broad local switch over every internal label");
            t.IsTrue(generated.find("runtime->dispatchGuestBranch(rdram, ctx, jumpTarget") != std::string::npos,
                     "unresolved JALR should dispatch through the runtime branch helper");
            t.IsTrue(generated.find("PS2Runtime::GuestBranchKind::IndirectCall") != std::string::npos,
                     "JALR should retain indirect-call dispatch kind");
            t.IsTrue(generated.find("0x1514u, 0x151Cu") != std::string::npos,
                     "JALR should pass call-site and fallthrough PCs to runtime dispatch");
        });

        tc.Run("JALR fallback should not expose epilogue tail-jump labels", [](TestCase &t) {
            Function func;
            func.name = "jalr_epilogue_guard";
            func.start = 0x2000;
            func.end = 0x2030;
            func.isRecompiled = true;
            func.isStub = false;

            Instruction prolog{};
            prolog.address = 0x2000;
            prolog.opcode = OPCODE_ADDIU;
            prolog.rs = 29;
            prolog.rt = 29;
            prolog.simmediate = static_cast<uint32_t>(static_cast<int32_t>(-0x20));
            prolog.raw = 0;

            Instruction saveRa{};
            saveRa.address = 0x2004;
            saveRa.opcode = OPCODE_SD;
            saveRa.rs = 29;
            saveRa.rt = 31;
            saveRa.simmediate = 0x10;
            saveRa.raw = 0;

            // Dynamic callback entry point.
            Instruction jalr = makeJalr(0x2008, 2, 31);
            Instruction jalrDelay = makeNop(0x200C);

            Instruction restoreRa{};
            restoreRa.address = 0x2010;
            restoreRa.opcode = OPCODE_LD;
            restoreRa.rs = 29;
            restoreRa.rt = 31;
            restoreRa.simmediate = 0x10;
            restoreRa.raw = 0;

            // Tail jump sequence that must not be reachable from jalr fallback dispatch.
            Instruction tailJump{};
            tailJump.address = 0x2014;
            tailJump.opcode = OPCODE_J;
            tailJump.target = (0x3000u >> 2) & 0x3FFFFFFu;
            tailJump.hasDelaySlot = true;
            tailJump.raw = 0;

            Instruction tailDelay{};
            tailDelay.address = 0x2018;
            tailDelay.opcode = OPCODE_ADDIU;
            tailDelay.rs = 29;
            tailDelay.rt = 29;
            tailDelay.simmediate = 0x20;
            tailDelay.raw = 0;

            CodeGenerator gen({}, {});
            std::string generated = gen.generateFunction(
                func,
                {prolog, saveRa, jalr, jalrDelay, restoreRa, tailJump, tailDelay},
                false);
            printGeneratedCode("JALR fallback should not expose epilogue tail-jump labels", generated);

            t.IsTrue(generated.find("case 0x2014u: goto label_2014;") == std::string::npos,
                     "jalr fallback should not dispatch directly to epilogue tail-jump block");
            t.IsTrue(generated.find("case 0x2018u: goto label_2018;") == std::string::npos,
                     "jalr fallback should not dispatch directly to tail-jump delay slot");
        });

        tc.Run("VU random helpers emit line comments on separate lines", [](TestCase &t) {
            CodeGenerator gen({}, {});

            Instruction inst{};
            inst.rd = 7;
            inst.vectorInfo.fsf = 2;

            std::string vrnext = gen.translateVU_VRNEXT(inst);
            printGeneratedCode("VU random helpers emit line comments on separate lines - VRNEXT", vrnext);
            t.IsTrue(vrnext.find("// Simple LFSR-based random number generation (PS2-like behavior)\n"
                                 "    uint32_t feedback") != std::string::npos,
                     "VRNEXT should place the generated line comment on its own line");

            std::string vrinit = gen.translateVU_VRINIT(inst);
            printGeneratedCode("VU random helpers emit line comments on separate lines - VRINIT", vrinit);
            t.IsTrue(vrinit.find("// PS2 uses a specific LFSR initialization pattern\n"
                                 "    if (seed == 0) seed = 1;") != std::string::npos,
                     "VRINIT should place the generated line comment on its own line");

            std::string vrxor = gen.translateVU_VRXOR(inst);
            printGeneratedCode("VU random helpers emit line comments on separate lines - VRXOR", vrxor);
            t.IsTrue(vrxor.find("// XOR the current random value with the data from the VU vector register\n"
                                "    __m128i xored") != std::string::npos,
                     "VRXOR should keep the XOR comment on its own line");
            t.IsTrue(vrxor.find("// Apply a simple mixing function similar to PS2's LFSR\n"
                                "    __m128i mixed") != std::string::npos,
                     "VRXOR should keep the LFSR comment on its own line");
        });

        tc.Run("resolveStubTarget allows leading underscore alias", [](TestCase &t) {
            t.Equals(PS2Recompiler::resolveStubTarget("_rand"), StubTarget::Stub,
                     "_rand should resolve via rand stub alias");
            t.Equals(PS2Recompiler::resolveStubTarget("_GetThreadId"), StubTarget::Syscall,
                     "_GetThreadId should resolve via GetThreadId syscall alias");
            t.Equals(PS2Recompiler::resolveStubTarget("_DefinitelyNotARealCall"), StubTarget::Unknown,
                     "unknown names must still stay unknown");
        });
    
    });
}
