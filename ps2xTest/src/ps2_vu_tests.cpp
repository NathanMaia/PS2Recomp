#include "MiniTest.h"
#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"
#include "runtime/ps2_memory.h"
#include "runtime/ps2_vu1.h"
#include "runtime/gs/gs_frontend.h"
#include "Kernel/Stubs/VU.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <vector>

namespace
{
    constexpr float kEps = 1e-4f;

    bool nearlyEqual(float a, float b, float eps = kEps)
    {
        return std::fabs(a - b) <= eps;
    }

    constexpr uint32_t kDst = 0x1000u;
    constexpr uint32_t kA = 0x1100u;
    constexpr uint32_t kB = 0x1200u;
    constexpr uint32_t kC = 0x1300u;
    constexpr uint32_t kD = 0x1400u;
    constexpr uint32_t kDst2 = 0x1500u;
    constexpr uint32_t kArr = 0x1600u;
    constexpr uint32_t kOut = 0x1700u;
    constexpr uint32_t kOut2 = 0x1800u;
    constexpr uint32_t kSp = 0x1900u;

    struct VuEnv
    {
        std::vector<uint8_t> rdram;
        R5900Context ctx{};
        PS2Runtime runtime;

        VuEnv() : rdram(PS2_RAM_SIZE, 0)
        {
            std::memset(&ctx, 0, sizeof(ctx));
        }
    };

    void writeVec4(VuEnv &env, uint32_t addr, float x, float y, float z, float w)
    {
        float v[4] = {x, y, z, w};
        std::memcpy(getMemPtr(env.rdram.data(), addr), v, sizeof(v));
    }

    void readVec4f(VuEnv &env, uint32_t addr, float (&out)[4])
    {
        std::memcpy(out, getConstMemPtr(env.rdram.data(), addr), sizeof(out));
    }

    void readVec4i(VuEnv &env, uint32_t addr, int32_t (&out)[4])
    {
        std::memcpy(out, getConstMemPtr(env.rdram.data(), addr), sizeof(out));
    }

    void writeMat4(VuEnv &env, uint32_t addr, const float (&m)[16])
    {
        std::memcpy(getMemPtr(env.rdram.data(), addr), m, sizeof(m));
    }

    void readMat4(VuEnv &env, uint32_t addr, float (&out)[16])
    {
        std::memcpy(out, getConstMemPtr(env.rdram.data(), addr), sizeof(out));
    }

    void makeIdentity(float (&m)[16])
    {
        std::fill(std::begin(m), std::end(m), 0.0f);
        m[0] = 1.0f;
        m[5] = 1.0f;
        m[10] = 1.0f;
        m[15] = 1.0f;
    }

    uint32_t floatBits(float f)
    {
        return std::bit_cast<uint32_t>(f);
    }

    // True when the exponent field is all ones, i.e. the float is Inf or NaN.
    bool hasInfOrNaNBits(float f)
    {
        return (std::bit_cast<uint32_t>(f) & 0x7F800000u) == 0x7F800000u;
    }
}

void register_ps2_vu_tests()
{
    MiniTest::Case("PS2VU0Math", [](TestCase &tc)
    {
        tc.Run("MulVector_componentwise", [](TestCase &t)
        {
            VuEnv env;
            writeVec4(env, kA, 2.0f, 3.0f, 4.0f, 5.0f);
            writeVec4(env, kB, 10.0f, 10.0f, 10.0f, 10.0f);
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kB);
            ps2_stubs::sceVu0MulVector(env.rdram.data(), &env.ctx, &env.runtime);
            float out[4]{};
            readVec4f(env, kDst, out);
            t.IsTrue(nearlyEqual(out[0], 20.0f) && nearlyEqual(out[1], 30.0f) &&
                         nearlyEqual(out[2], 40.0f) && nearlyEqual(out[3], 50.0f),
                     "MulVector should multiply lanes component-wise");
        });

        tc.Run("ScaleVectorXYZ_scales_xyz", [](TestCase &t)
        {
            VuEnv env;
            writeVec4(env, kA, 2.0f, 4.0f, 6.0f, 9.0f);
            env.ctx.f[12] = 3.0f;
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            ps2_stubs::sceVu0ScaleVectorXYZ(env.rdram.data(), &env.ctx, &env.runtime);
            float out[4]{};
            readVec4f(env, kDst, out);
            t.IsTrue(nearlyEqual(out[0], 6.0f) && nearlyEqual(out[1], 12.0f) && nearlyEqual(out[2], 18.0f),
                     "ScaleVectorXYZ should scale xyz by f12");
        });

        tc.Run("ScaleVectorXYZ_w_passthrough", [](TestCase &t)
        {
            VuEnv env;
            writeVec4(env, kA, 2.0f, 4.0f, 6.0f, 9.0f);
            env.ctx.f[12] = 3.0f;
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            ps2_stubs::sceVu0ScaleVectorXYZ(env.rdram.data(), &env.ctx, &env.runtime);
            float out[4]{};
            readVec4f(env, kDst, out);
            t.IsTrue(nearlyEqual(out[3], 9.0f), "ScaleVectorXYZ should pass w through unscaled");
        });

        tc.Run("ClampVector_low", [](TestCase &t)
        {
            VuEnv env;
            writeVec4(env, kA, -5.0f, -10.0f, 50.0f, 3.0f);
            env.ctx.f[12] = 0.0f;
            env.ctx.f[13] = 100.0f;
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            ps2_stubs::sceVu0ClampVector(env.rdram.data(), &env.ctx, &env.runtime);
            float out[4]{};
            readVec4f(env, kDst, out);
            t.IsTrue(nearlyEqual(out[0], 0.0f) && nearlyEqual(out[1], 0.0f), "ClampVector should clamp below lo");
        });

        tc.Run("ClampVector_high", [](TestCase &t)
        {
            VuEnv env;
            writeVec4(env, kA, -5.0f, 20.0f, 50.0f, 3.0f);
            env.ctx.f[12] = -100.0f;
            env.ctx.f[13] = 10.0f;
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            ps2_stubs::sceVu0ClampVector(env.rdram.data(), &env.ctx, &env.runtime);
            float out[4]{};
            readVec4f(env, kDst, out);
            t.IsTrue(nearlyEqual(out[1], 10.0f) && nearlyEqual(out[2], 10.0f), "ClampVector should clamp above hi");
        });

        tc.Run("DivVector_reciprocal", [](TestCase &t)
        {
            VuEnv env;
            writeVec4(env, kA, 2.0f, 4.0f, 6.0f, 8.0f);
            env.ctx.f[12] = 2.0f;
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            ps2_stubs::sceVu0DivVector(env.rdram.data(), &env.ctx, &env.runtime);
            float out[4]{};
            readVec4f(env, kDst, out);
            t.IsTrue(nearlyEqual(out[0], 1.0f) && nearlyEqual(out[1], 2.0f) &&
                         nearlyEqual(out[2], 3.0f) && nearlyEqual(out[3], 4.0f),
                     "DivVector should multiply by the reciprocal of the divisor");
        });

        tc.Run("DivVector_divzero_zero", [](TestCase &t)
        {
            VuEnv env;
            writeVec4(env, kA, 5.0f, 5.0f, 5.0f, 5.0f);
            env.ctx.f[12] = 0.0f;
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            ps2_stubs::sceVu0DivVector(env.rdram.data(), &env.ctx, &env.runtime);
            float out[4]{};
            readVec4f(env, kDst, out);
            t.IsTrue(nearlyEqual(out[0], 0.0f) && nearlyEqual(out[1], 0.0f) &&
                         nearlyEqual(out[2], 0.0f) && nearlyEqual(out[3], 0.0f),
                     "DivVector should produce finite zero, not Inf/NaN, when the divisor is zero");
        });

        tc.Run("DivVectorXYZ_w_passthrough", [](TestCase &t)
        {
            VuEnv env;
            writeVec4(env, kA, 2.0f, 4.0f, 6.0f, 9.0f);
            env.ctx.f[12] = 2.0f;
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            ps2_stubs::sceVu0DivVectorXYZ(env.rdram.data(), &env.ctx, &env.runtime);
            float out[4]{};
            readVec4f(env, kDst, out);
            t.IsTrue(nearlyEqual(out[3], 9.0f), "DivVectorXYZ should pass w through unchanged");
        });

        tc.Run("InterVector_lerp", [](TestCase &t)
        {
            VuEnv env;
            writeVec4(env, kA, 10.0f, 10.0f, 10.0f, 10.0f);
            writeVec4(env, kB, 0.0f, 0.0f, 0.0f, 0.0f);
            env.ctx.f[12] = 0.25f;
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kB);
            ps2_stubs::sceVu0InterVector(env.rdram.data(), &env.ctx, &env.runtime);
            float out[4]{};
            readVec4f(env, kDst, out);
            t.IsTrue(nearlyEqual(out[0], 2.5f) && nearlyEqual(out[3], 2.5f),
                     "InterVector should lerp as a*t + b*(1-t)");
        });

        tc.Run("InterVectorXYZ_w_from_a", [](TestCase &t)
        {
            VuEnv env;
            writeVec4(env, kA, 10.0f, 10.0f, 10.0f, 99.0f);
            writeVec4(env, kB, 0.0f, 0.0f, 0.0f, 0.0f);
            env.ctx.f[12] = 0.25f;
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kB);
            ps2_stubs::sceVu0InterVectorXYZ(env.rdram.data(), &env.ctx, &env.runtime);
            float out[4]{};
            readVec4f(env, kDst, out);
            t.IsTrue(nearlyEqual(out[3], 99.0f), "InterVectorXYZ should take w unmodified from a");
        });

        tc.Run("TransMatrix_adds_translation", [](TestCase &t)
        {
            VuEnv env;
            float src[16] = {
                1, 0, 0, 0,
                0, 1, 0, 0,
                0, 0, 1, 0,
                100, 200, 300, 1};
            writeMat4(env, kA, src);
            writeVec4(env, kB, 5.0f, 6.0f, 7.0f, 0.0f);
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kB);
            ps2_stubs::sceVu0TransMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float out[16]{};
            readMat4(env, kDst, out);
            t.IsTrue(nearlyEqual(out[12], 105.0f) && nearlyEqual(out[13], 206.0f) && nearlyEqual(out[14], 307.0f),
                     "TransMatrix should add the translation vector onto row3.xyz");
        });

        tc.Run("TransMatrix_rows_unchanged", [](TestCase &t)
        {
            VuEnv env;
            float src[16] = {
                1, 2, 3, 4,
                5, 6, 7, 8,
                9, 10, 11, 12,
                100, 200, 300, 1};
            writeMat4(env, kA, src);
            writeVec4(env, kB, 1.0f, 1.0f, 1.0f, 0.0f);
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kB);
            ps2_stubs::sceVu0TransMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float out[16]{};
            readMat4(env, kDst, out);
            t.IsTrue(nearlyEqual(out[0], 1.0f) && nearlyEqual(out[5], 6.0f) && nearlyEqual(out[10], 11.0f) &&
                         nearlyEqual(out[15], 1.0f),
                     "TransMatrix should leave rows 0-2 and row3.w copied verbatim from src");
        });

        tc.Run("MulMatrix_identity_left", [](TestCase &t)
        {
            VuEnv env;
            float ident[16]{};
            makeIdentity(ident);
            float a[16] = {
                1, 2, 3, 4,
                5, 6, 7, 8,
                9, 10, 11, 12,
                13, 14, 15, 16};
            writeMat4(env, kA, ident);
            writeMat4(env, kB, a);
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kB);
            ps2_stubs::sceVu0MulMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float out[16]{};
            readMat4(env, kDst, out);
            bool allMatch = true;
            for (int i = 0; i < 16; ++i)
            {
                if (!nearlyEqual(out[i], a[i]))
                {
                    allMatch = false;
                }
            }
            t.IsTrue(allMatch, "MulMatrix(dst, I, A) should equal A");
        });

        tc.Run("MulMatrix_equals_arg2_times_arg1", [](TestCase &t)
        {
            VuEnv env;
            float m0[16] = {
                1, 3, 2, 4,
                5, 2, 6, 1,
                3, 7, 1, 5,
                2, 4, 3, 1};
            float m1[16] = {
                1, 2, 3, 4,
                5, 6, 7, 8,
                9, 10, 11, 12,
                13, 14, 15, 16};
            float expected[16]{};
            for (int i = 0; i < 4; ++i)
            {
                for (int j = 0; j < 4; ++j)
                {
                    float sum = 0.0f;
                    for (int k = 0; k < 4; ++k)
                    {
                        // libvu0 walks the rows of the third argument over the second's.
                        sum += m1[4 * i + k] * m0[4 * k + j];
                    }
                    expected[4 * i + j] = sum;
                }
            }
            writeMat4(env, kA, m0);
            writeMat4(env, kB, m1);
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kB);
            ps2_stubs::sceVu0MulMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float out[16]{};
            readMat4(env, kDst, out);
            bool allMatch = true;
            for (int i = 0; i < 16; ++i)
            {
                if (!nearlyEqual(out[i], expected[i]))
                {
                    allMatch = false;
                }
            }
            t.IsTrue(allMatch, "MulMatrix(dst, m0, m1) should equal m1*m0, as libvu0 computes it");
        });

        tc.Run("RotMatrix_Z_matches_RotMatrixZ", [](TestCase &t)
        {
            VuEnv env;
            float ident[16]{};
            makeIdentity(ident);
            const float angle = 0.3f;
            writeMat4(env, kA, ident);
            writeVec4(env, kB, 0.0f, 0.0f, angle, 0.0f);
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kB);
            ps2_stubs::sceVu0RotMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float rotOut[16]{};
            readMat4(env, kDst, rotOut);

            VuEnv env2;
            writeMat4(env2, kA, ident);
            env2.ctx.f[12] = angle;
            SET_GPR_U32(&env2.ctx, 4, kDst2);
            SET_GPR_U32(&env2.ctx, 5, kA);
            ps2_stubs::sceVu0RotMatrixZ(env2.rdram.data(), &env2.ctx, &env2.runtime);
            float zOut[16]{};
            readMat4(env2, kDst2, zOut);

            bool allMatch = true;
            for (int i = 0; i < 16; ++i)
            {
                if (!nearlyEqual(rotOut[i], zOut[i]))
                {
                    allMatch = false;
                }
            }
            t.IsTrue(allMatch, "RotMatrix with rotVec=(0,0,angle) should match RotMatrixZ(angle)");
        });

        tc.Run("RotMatrix_X_matches_RotMatrixX", [](TestCase &t)
        {
            VuEnv env;
            float ident[16]{};
            makeIdentity(ident);
            const float angle = 0.4f;
            writeMat4(env, kA, ident);
            writeVec4(env, kB, angle, 0.0f, 0.0f, 0.0f);
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kB);
            ps2_stubs::sceVu0RotMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float rotOut[16]{};
            readMat4(env, kDst, rotOut);

            VuEnv env2;
            writeMat4(env2, kA, ident);
            env2.ctx.f[12] = angle;
            SET_GPR_U32(&env2.ctx, 4, kDst2);
            SET_GPR_U32(&env2.ctx, 5, kA);
            ps2_stubs::sceVu0RotMatrixX(env2.rdram.data(), &env2.ctx, &env2.runtime);
            float xOut[16]{};
            readMat4(env2, kDst2, xOut);

            bool allMatch = true;
            for (int i = 0; i < 16; ++i)
            {
                if (!nearlyEqual(rotOut[i], xOut[i]))
                {
                    allMatch = false;
                }
            }
            t.IsTrue(allMatch, "RotMatrix with rotVec=(angle,0,0) should match RotMatrixX(angle)");
        });

        tc.Run("RotMatrix_Y_matches_RotMatrixY", [](TestCase &t)
        {
            VuEnv env;
            float ident[16]{};
            makeIdentity(ident);
            const float angle = 0.5f;
            writeMat4(env, kA, ident);
            writeVec4(env, kB, 0.0f, angle, 0.0f, 0.0f);
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kB);
            ps2_stubs::sceVu0RotMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float rotOut[16]{};
            readMat4(env, kDst, rotOut);

            VuEnv env2;
            writeMat4(env2, kA, ident);
            env2.ctx.f[12] = angle;
            SET_GPR_U32(&env2.ctx, 4, kDst2);
            SET_GPR_U32(&env2.ctx, 5, kA);
            ps2_stubs::sceVu0RotMatrixY(env2.rdram.data(), &env2.ctx, &env2.runtime);
            float yOut[16]{};
            readMat4(env2, kDst2, yOut);

            bool allMatch = true;
            for (int i = 0; i < 16; ++i)
            {
                if (!nearlyEqual(rotOut[i], yOut[i]))
                {
                    allMatch = false;
                }
            }
            t.IsTrue(allMatch, "RotMatrix with rotVec=(0,angle,0) should match RotMatrixY(angle)");
        });

        tc.Run("RotMatrix_multi_axis_order", [](TestCase &t)
        {
            // RotMatrix composes dst = src * Rz * Ry * Rx (Z first, then Y, then X).
            // Cross-check against chaining the trusted single-axis siblings in the
            // same order. Distinct nonzero angles about non-commuting axes make the
            // ordering observable: reordering the three composition steps diverges.
            VuEnv env;
            float ident[16]{};
            makeIdentity(ident);
            const float ax = 0.3f, ay = 0.5f, az = 0.7f;

            writeMat4(env, kA, ident);
            writeVec4(env, kB, ax, ay, az, 0.0f);
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kB);
            ps2_stubs::sceVu0RotMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float rotOut[16]{};
            readMat4(env, kDst, rotOut);

            // Reference: RotMatrixX(RotMatrixY(RotMatrixZ(src, az), ay), ax).
            VuEnv env2;
            writeMat4(env2, kA, ident);
            env2.ctx.f[12] = az;
            SET_GPR_U32(&env2.ctx, 4, kB); // kB <- src * Rz
            SET_GPR_U32(&env2.ctx, 5, kA);
            ps2_stubs::sceVu0RotMatrixZ(env2.rdram.data(), &env2.ctx, &env2.runtime);
            env2.ctx.f[12] = ay;
            SET_GPR_U32(&env2.ctx, 4, kC); // kC <- (src*Rz) * Ry
            SET_GPR_U32(&env2.ctx, 5, kB);
            ps2_stubs::sceVu0RotMatrixY(env2.rdram.data(), &env2.ctx, &env2.runtime);
            env2.ctx.f[12] = ax;
            SET_GPR_U32(&env2.ctx, 4, kD); // kD <- (src*Rz*Ry) * Rx
            SET_GPR_U32(&env2.ctx, 5, kC);
            ps2_stubs::sceVu0RotMatrixX(env2.rdram.data(), &env2.ctx, &env2.runtime);
            float refOut[16]{};
            readMat4(env2, kD, refOut);

            bool allMatch = true;
            for (int i = 0; i < 16; ++i)
            {
                if (!nearlyEqual(rotOut[i], refOut[i], 1e-3f))
                {
                    allMatch = false;
                }
            }
            t.IsTrue(allMatch,
                     "RotMatrix(src,(ax,ay,az)) should equal RotMatrixX(RotMatrixY(RotMatrixZ(src,az),ay),ax)");
        });

        tc.Run("InversMatrix_transposes_rotation", [](TestCase &t)
        {
            VuEnv env;
            float in[16] = {
                1, 2, 3, 0,
                4, 5, 6, 0,
                7, 8, 9, 0,
                100, 200, 300, 1};
            writeMat4(env, kA, in);
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            ps2_stubs::sceVu0InversMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float out[16]{};
            readMat4(env, kDst, out);
            t.IsTrue(nearlyEqual(out[1], 4.0f), "InversMatrix should transpose the 3x3 rotation block");
        });

        tc.Run("InversMatrix_negRt_translation", [](TestCase &t)
        {
            VuEnv env;
            float in[16] = {
                1, 2, 3, 0,
                4, 5, 6, 0,
                7, 8, 9, 0,
                100, 200, 300, 1};
            writeMat4(env, kA, in);
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            ps2_stubs::sceVu0InversMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float out[16]{};
            readMat4(env, kDst, out);
            // Corrected rigid-inverse translation = -t*R^T (t dotted with rotation
            // ROWS). t=(100,200,300), R rows (1,2,3)/(4,5,6)/(7,8,9):
            // out[12]=-(100+400+900)=-1400, out[13]=-(400+1000+1800)=-3200,
            // out[14]=-(700+1600+2700)=-5000.
            t.IsTrue(nearlyEqual(out[12], -1400.0f) && nearlyEqual(out[13], -3200.0f) &&
                         nearlyEqual(out[14], -5000.0f),
                     "InversMatrix translation row should be -t*R^T (t dotted with rotation rows)");
        });

        tc.Run("InversMatrix_roundtrip_identity", [](TestCase &t)
        {
            VuEnv env;
            float ident[16]{};
            makeIdentity(ident);
            writeMat4(env, kA, ident);
            env.ctx.f[12] = 0.5f;
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            ps2_stubs::sceVu0RotMatrixZ(env.rdram.data(), &env.ctx, &env.runtime);
            float rot[16]{};
            readMat4(env, kDst, rot);

            writeMat4(env, kB, rot);
            SET_GPR_U32(&env.ctx, 4, kDst2);
            SET_GPR_U32(&env.ctx, 5, kB);
            ps2_stubs::sceVu0InversMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float inv[16]{};
            readMat4(env, kDst2, inv);

            writeMat4(env, kC, inv);
            writeMat4(env, kD, rot);
            SET_GPR_U32(&env.ctx, 4, kOut);
            SET_GPR_U32(&env.ctx, 5, kC);
            SET_GPR_U32(&env.ctx, 6, kD);
            ps2_stubs::sceVu0MulMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float product[16]{};
            readMat4(env, kOut, product);

            float ident2[16]{};
            makeIdentity(ident2);
            bool allMatch = true;
            for (int i = 0; i < 16; ++i)
            {
                if (!nearlyEqual(product[i], ident2[i], 1e-3f))
                {
                    allMatch = false;
                }
            }
            t.IsTrue(allMatch, "R * InversMatrix(R) should be the identity for a pure rotation");
        });

        tc.Run("InversMatrix_roundtrip_rigid", [](TestCase &t)
        {
            // M = rotation (Z by 0.5) with a NONZERO translation row. Its rigid
            // inverse must satisfy M * InversMatrix(M) == I, which exercises the
            // translation term (the pure-rotation roundtrip above leaves it zero).
            VuEnv env;
            float ident[16]{};
            makeIdentity(ident);
            writeMat4(env, kA, ident);
            env.ctx.f[12] = 0.5f;
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            ps2_stubs::sceVu0RotMatrixZ(env.rdram.data(), &env.ctx, &env.runtime);
            float M[16]{};
            readMat4(env, kDst, M);
            M[12] = 3.0f;
            M[13] = 7.0f;
            M[14] = -2.0f; // nonzero translation
            writeMat4(env, kB, M);

            SET_GPR_U32(&env.ctx, 4, kDst2);
            SET_GPR_U32(&env.ctx, 5, kB);
            ps2_stubs::sceVu0InversMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float inv[16]{};
            readMat4(env, kDst2, inv);

            writeMat4(env, kC, M);
            writeMat4(env, kD, inv);
            SET_GPR_U32(&env.ctx, 4, kOut);
            SET_GPR_U32(&env.ctx, 5, kC); // M
            SET_GPR_U32(&env.ctx, 6, kD); // InversMatrix(M)
            ps2_stubs::sceVu0MulMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float product[16]{};
            readMat4(env, kOut, product);

            float ident2[16]{};
            makeIdentity(ident2);
            bool allMatch = true;
            for (int i = 0; i < 16; ++i)
            {
                if (!nearlyEqual(product[i], ident2[i], 1e-3f))
                {
                    allMatch = false;
                }
            }
            t.IsTrue(allMatch, "M * InversMatrix(M) should be identity for a rotation+translation");
        });

        tc.Run("CameraMatrix_orthonormal_basis", [](TestCase &t)
        {
            VuEnv env;
            writeVec4(env, kA, 0.0f, 0.0f, 0.0f, 1.0f); // eye
            writeVec4(env, kB, 0.0f, 0.0f, 1.0f, 0.0f); // fwd
            writeVec4(env, kC, 0.0f, 1.0f, 0.0f, 0.0f); // up
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kB);
            SET_GPR_U32(&env.ctx, 7, kC);
            ps2_stubs::sceVu0CameraMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float out[16]{};
            readMat4(env, kDst, out);
            float ident[16]{};
            makeIdentity(ident);
            bool allMatch = true;
            for (int i = 0; i < 16; ++i)
            {
                if (!nearlyEqual(out[i], ident[i], 1e-3f))
                {
                    allMatch = false;
                }
            }
            t.IsTrue(allMatch, "CameraMatrix at the origin with a standard basis should be the identity");
        });

        tc.Run("CameraMatrix_nonorigin_eye_maps_to_origin", [](TestCase &t)
        {
            // The world-to-view matrix must map the eye point to the view-space
            // origin. A diagonal fwd gives a NON-symmetric (45-deg Y) rotation, so
            // the translation-row formula is actually exercised: with the wrong
            // (column-dotted) term the eye does NOT map to the origin.
            VuEnv env;
            writeVec4(env, kA, 10.0f, 20.0f, 30.0f, 1.0f); // eye (w=1)
            writeVec4(env, kB, 1.0f, 0.0f, 1.0f, 0.0f);    // fwd (diagonal)
            writeVec4(env, kC, 0.0f, 1.0f, 0.0f, 0.0f);    // up
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kB);
            SET_GPR_U32(&env.ctx, 7, kC);
            ps2_stubs::sceVu0CameraMatrix(env.rdram.data(), &env.ctx, &env.runtime);

            // ApplyMatrix(dst, matrix, src) computes src*matrix; eye*view xyz ~ 0.
            SET_GPR_U32(&env.ctx, 4, kOut);
            SET_GPR_U32(&env.ctx, 5, kDst); // the camera (world-to-view) matrix
            SET_GPR_U32(&env.ctx, 6, kA);   // eye
            ps2_stubs::sceVu0ApplyMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float mapped[4]{};
            readVec4f(env, kOut, mapped);
            t.IsTrue(nearlyEqual(mapped[0], 0.0f, 1e-3f) && nearlyEqual(mapped[1], 0.0f, 1e-3f) &&
                         nearlyEqual(mapped[2], 0.0f, 1e-3f),
                     "CameraMatrix should map the eye point to the view-space origin");
        });

        tc.Run("NormalLightMatrix_neg_normalized", [](TestCase &t)
        {
            VuEnv env;
            writeVec4(env, kA, 1.0f, 0.0f, 0.0f, 0.0f);
            writeVec4(env, kB, 0.0f, 1.0f, 0.0f, 0.0f);
            writeVec4(env, kC, 0.0f, 0.0f, 1.0f, 0.0f);
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kB);
            SET_GPR_U32(&env.ctx, 7, kC);
            ps2_stubs::sceVu0NormalLightMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float out[16]{};
            readMat4(env, kDst, out);
            t.IsTrue(nearlyEqual(out[0], -1.0f), "NormalLightMatrix rows should be normalize(-light)");
        });

        tc.Run("NormalLightMatrix_transposed", [](TestCase &t)
        {
            // Magnitudes (not signs) distinguish rows 6/9 here so this test
            // stays independent of NormalLightMatrix_neg_normalized's sign
            // convention: l1's direction has a 0.8-magnitude z component,
            // l2's a 1.0-magnitude y component. Only a genuine row<->column
            // transpose swaps which magnitude lands at out[6] vs out[9].
            VuEnv env;
            writeVec4(env, kA, 1.0f, 0.0f, 0.0f, 0.0f);
            writeVec4(env, kB, 0.0f, 3.0f, 4.0f, 0.0f);
            writeVec4(env, kC, 0.0f, -1.0f, 0.0f, 0.0f);
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kB);
            SET_GPR_U32(&env.ctx, 7, kC);
            ps2_stubs::sceVu0NormalLightMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float out[16]{};
            readMat4(env, kDst, out);
            t.IsTrue(nearlyEqual(std::fabs(out[6]), 1.0f) && nearlyEqual(std::fabs(out[9]), 0.8f),
                     "NormalLightMatrix should transpose the light-direction rows into columns");
        });

        tc.Run("LightColorMatrix_verbatim_rows", [](TestCase &t)
        {
            VuEnv env;
            writeVec4(env, kA, 1.0f, 2.0f, 3.0f, 4.0f);
            writeVec4(env, kB, 5.0f, 6.0f, 7.0f, 8.0f);
            writeVec4(env, kC, 9.0f, 10.0f, 11.0f, 12.0f);
            writeVec4(env, kD, 13.0f, 14.0f, 15.0f, 16.0f);
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kB);
            SET_GPR_U32(&env.ctx, 7, kC);
            SET_GPR_U32(&env.ctx, 8, kD);
            ps2_stubs::sceVu0LightColorMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float out[16]{};
            readMat4(env, kDst, out);
            t.IsTrue(nearlyEqual(out[4], 5.0f) && nearlyEqual(out[8], 9.0f) && nearlyEqual(out[12], 13.0f),
                     "LightColorMatrix should copy the 4 color vectors verbatim into the 4 rows");
        });

        tc.Run("Normalize_xyz_length_w_zero", [](TestCase &t)
        {
            // libvu0 squares with vmul.xyz and scales with vmulq.xyz into a zeroed vf6.
            VuEnv env;
            writeVec4(env, kA, 3.0f, 0.0f, 4.0f, 1.0f);
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            ps2_stubs::sceVu0Normalize(env.rdram.data(), &env.ctx, &env.runtime);
            float out[4]{};
            readVec4f(env, kDst, out);
            t.IsTrue(nearlyEqual(out[0], 0.6f) && nearlyEqual(out[1], 0.0f) && nearlyEqual(out[2], 0.8f) &&
                         out[3] == 0.0f,
                     "Normalize should measure x, y and z only and write w as 0");
        });

        tc.Run("Normalize_small_nonzero_and_zero", [](TestCase &t)
        {
            // The VU normalizes any nonzero length; only a zero length is left at zero.
            VuEnv env;
            writeVec4(env, kA, 1.0e-7f, 0.0f, 0.0f, 1.0f);
            writeVec4(env, kB, 0.0f, 0.0f, 0.0f, 1.0f);
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            ps2_stubs::sceVu0Normalize(env.rdram.data(), &env.ctx, &env.runtime);
            SET_GPR_U32(&env.ctx, 4, kDst2);
            SET_GPR_U32(&env.ctx, 5, kB);
            ps2_stubs::sceVu0Normalize(env.rdram.data(), &env.ctx, &env.runtime);
            float small[4]{}, zero[4]{};
            readVec4f(env, kDst, small);
            readVec4f(env, kDst2, zero);
            t.IsTrue(nearlyEqual(small[0], 1.0f) && small[1] == 0.0f && small[2] == 0.0f && small[3] == 0.0f,
                     "Normalize should scale a tiny nonzero vector to unit length");
            t.IsTrue(zero[0] == 0.0f && zero[1] == 0.0f && zero[2] == 0.0f && zero[3] == 0.0f,
                     "Normalize should leave the zero vector at zero rather than divide by zero");
        });

        tc.Run("ScaleVector_scale_from_f12_only", [](TestCase &t)
        {
            // libvu0 moves f12 into vf5 and runs vmulx.xyzw; $a2 plays no part.
            VuEnv env;
            writeVec4(env, kA, 2.0f, 3.0f, 4.0f, 5.0f);
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, 0x3F800000u); // 1.0f as a stray $a2
            env.ctx.f[12] = 0.0f;
            ps2_stubs::sceVu0ScaleVector(env.rdram.data(), &env.ctx, &env.runtime);
            float zeroed[4]{};
            readVec4f(env, kDst, zeroed);
            t.IsTrue(zeroed[0] == 0.0f && zeroed[1] == 0.0f && zeroed[2] == 0.0f && zeroed[3] == 0.0f,
                     "ScaleVector by an f12 of 0 should zero all four lanes, whatever $a2 holds");

            env.ctx.f[12] = 2.0f;
            ps2_stubs::sceVu0ScaleVector(env.rdram.data(), &env.ctx, &env.runtime);
            float scaled[4]{};
            readVec4f(env, kDst, scaled);
            t.IsTrue(nearlyEqual(scaled[0], 4.0f) && nearlyEqual(scaled[1], 6.0f) &&
                         nearlyEqual(scaled[2], 8.0f) && nearlyEqual(scaled[3], 10.0f),
                     "ScaleVector should scale all four lanes by f12");
        });

        tc.Run("InnerProduct_xyz_only", [](TestCase &t)
        {
            VuEnv env;
            writeVec4(env, kA, 1.0f, 2.0f, 3.0f, 10.0f);
            writeVec4(env, kB, 4.0f, 5.0f, 6.0f, 10.0f);
            SET_GPR_U32(&env.ctx, 4, kA);
            SET_GPR_U32(&env.ctx, 5, kB);
            ps2_stubs::sceVu0InnerProduct(env.rdram.data(), &env.ctx, &env.runtime);
            t.IsTrue(nearlyEqual(env.ctx.f[0], 32.0f), "InnerProduct should sum x, y and z, leaving w out");
        });

        tc.Run("RotTransPers_apply_persp_ftoi4", [](TestCase &t)
        {
            VuEnv env;
            float ident[16]{};
            makeIdentity(ident);
            writeMat4(env, kA, ident);
            writeVec4(env, kB, 32.0f, 64.0f, 16.0f, 2.0f);
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kB);
            SET_GPR_U32(&env.ctx, 7, 0u); // a zero flag keeps the full FTOI4
            ps2_stubs::sceVu0RotTransPers(env.rdram.data(), &env.ctx, &env.runtime);
            int32_t out[4]{};
            readVec4i(env, kDst, out);
            t.IsTrue(out[0] == 256 && out[1] == 512 && out[2] == 128 && out[3] == 32,
                     "RotTransPers should perspective-divide x/y/z then FTOI4, with w taking the un-divided FTOI4 value");
        });

        tc.Run("RotTransPers_ftoi0_zw_when_flag_set", [](TestCase &t)
        {
            VuEnv env;
            float ident[16]{};
            makeIdentity(ident);
            writeMat4(env, kA, ident);
            writeVec4(env, kB, 32.0f, 64.0f, 16.0f, 2.0f);
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kB);
            SET_GPR_U32(&env.ctx, 7, 1u); // a non-zero flag runs the vftoi0.zw
            ps2_stubs::sceVu0RotTransPers(env.rdram.data(), &env.ctx, &env.runtime);
            int32_t out[4]{};
            readVec4i(env, kDst, out);
            t.IsTrue(out[0] == 256 && out[1] == 512 && out[2] == 8 && out[3] == 2,
                     "RotTransPers should FTOI0-truncate z/w, and only z/w, when the flag is set");
        });

        tc.Run("RotTransPers_persp_wzero_zero", [](TestCase &t)
        {
            VuEnv env;
            float ident[16]{};
            makeIdentity(ident);
            writeMat4(env, kA, ident);
            writeVec4(env, kB, 5.0f, 5.0f, 5.0f, 0.0f);
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kB);
            SET_GPR_U32(&env.ctx, 7, 1u);
            ps2_stubs::sceVu0RotTransPers(env.rdram.data(), &env.ctx, &env.runtime);
            int32_t out[4]{};
            readVec4i(env, kDst, out);
            t.IsTrue(out[0] == 0 && out[1] == 0 && out[2] == 0,
                     "RotTransPers should produce finite zero (not Inf/NaN) when w is zero");
        });

        tc.Run("RotTransPers_nonidentity_matrix_apply", [](TestCase &t)
        {
            // The other RotTransPers/RotTransPersN cases feed an identity matrix,
            // which is symmetric and hides the matrix-apply lane indexing. This
            // case uses a NON-symmetric rotation+translation matrix so the per-lane
            // m[4*i+j] dot (v*M, translation in row 3) is actually exercised. The
            // 4th matrix column is (0,0,0,1) so w stays 1 and the perspective divide
            // is exact (q = 1/1 = 1, xyz unchanged). v = (1,2,3,1); hand-derived:
            //   t0 = m0*1 + m4*2 + m8*3  + m12*1 = 2 + 0  + 15 + 10 = 27
            //   t1 = m1*1 + m5*2 + m9*3  + m13*1 = 3 + 2  + 0  + 20 = 25
            //   t2 = m2*1 + m6*2 + m10*3 + m14*1 = 0 + 8  + 3  + 30 = 41
            //   t3 = m3*1 + m7*2 + m11*3 + m15*1 = 1
            // A zero flag keeps FTOI4 on every lane, x16: (432, 400, 656, 16).
            VuEnv env;
            float m[16] = {
                2.0f, 3.0f, 0.0f, 0.0f,
                0.0f, 1.0f, 4.0f, 0.0f,
                5.0f, 0.0f, 1.0f, 0.0f,
                10.0f, 20.0f, 30.0f, 1.0f,
            };
            writeMat4(env, kA, m);
            writeVec4(env, kB, 1.0f, 2.0f, 3.0f, 1.0f);
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kB);
            SET_GPR_U32(&env.ctx, 7, 0u); // a zero flag keeps the full FTOI4
            ps2_stubs::sceVu0RotTransPers(env.rdram.data(), &env.ctx, &env.runtime);
            int32_t out[4]{};
            readVec4i(env, kDst, out);
            t.IsTrue(out[0] == 432 && out[1] == 400 && out[2] == 656 && out[3] == 16,
                     "RotTransPers matrix-apply should dot the vertex with matrix rows (v*M, translation in row 3)");
        });

        tc.Run("RotTransPersN_iterates", [](TestCase &t)
        {
            VuEnv env;
            float ident[16]{};
            makeIdentity(ident);
            writeMat4(env, kA, ident);
            writeVec4(env, kArr, 1.0f, 2.0f, 3.0f, 4.0f);
            writeVec4(env, kArr + 16u, 10.0f, 20.0f, 30.0f, 40.0f);
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kArr);
            SET_GPR_U32(&env.ctx, 7, 2u);
            SET_GPR_U32(&env.ctx, 8, 0u);
            ps2_stubs::sceVu0RotTransPersN(env.rdram.data(), &env.ctx, &env.runtime);
            int32_t out0[4]{}, out1[4]{};
            readVec4i(env, kDst, out0);
            readVec4i(env, kDst + 16u, out1);
            t.IsTrue(out0[3] == 64, "RotTransPersN first vertex should use w=4");
            t.IsTrue(out1[3] == 640, "RotTransPersN second vertex should advance the input/output stride by 16 bytes");
        });

        tc.Run("ecossin_cos_sin", [](TestCase &t)
        {
            VuEnv env;
            const float angle = 1.0f;
            env.ctx.f[12] = angle;
            SET_GPR_U32(&env.ctx, 4, kDst);
            ps2_stubs::sceVu0ecossin(env.rdram.data(), &env.ctx, &env.runtime);
            float out[4]{};
            readVec4f(env, kDst, out);
            t.IsTrue(nearlyEqual(out[0], std::cos(angle)) && nearlyEqual(out[1], std::sin(angle)) &&
                         nearlyEqual(out[2], 0.0f) && nearlyEqual(out[3], 0.0f),
                     "ecossin should write {cos(angle), sin(angle), 0, 0}");
        });

        tc.Run("ClipScreen_inside_zero", [](TestCase &t)
        {
            VuEnv env;
            writeVec4(env, kA, 100.0f, 100.0f, 0.0f, 1.0f);
            SET_GPR_U32(&env.ctx, 4, kA);
            ps2_stubs::sceVu0ClipScreen(env.rdram.data(), &env.ctx, &env.runtime);
            t.Equals(getRegU32(&env.ctx, 2), 0u, "ClipScreen should return 0 for an in-bounds vertex");
        });

        tc.Run("ClipScreen_offscreen_nonzero", [](TestCase &t)
        {
            VuEnv env;
            writeVec4(env, kA, 5000.0f, 100.0f, 0.0f, 1.0f);
            SET_GPR_U32(&env.ctx, 4, kA);
            ps2_stubs::sceVu0ClipScreen(env.rdram.data(), &env.ctx, &env.runtime);
            t.Equals(getRegU32(&env.ctx, 2), 0x80u, "ClipScreen should return sticky sign when x exceeds 4096");
        });

        tc.Run("ClipScreen_negx_nonzero", [](TestCase &t)
        {
            VuEnv env;
            writeVec4(env, kA, -1.0f, 100.0f, 0.0f, 1.0f);
            SET_GPR_U32(&env.ctx, 4, kA);
            ps2_stubs::sceVu0ClipScreen(env.rdram.data(), &env.ctx, &env.runtime);
            t.Equals(getRegU32(&env.ctx, 2), 0x80u, "ClipScreen should reject every negative x");
        });

        tc.Run("ClipScreen3_ors_three", [](TestCase &t)
        {
            VuEnv env;
            writeVec4(env, kA, 0.0f, 5000.0f, 0.0f, 0.0f);
            writeVec4(env, kB, 0.0f, 0.0f, 0.0f, 0.0f);
            writeVec4(env, kC, 0.0f, -5000.0f, 0.0f, 0.0f);
            SET_GPR_U32(&env.ctx, 4, kA);
            SET_GPR_U32(&env.ctx, 5, kB);
            SET_GPR_U32(&env.ctx, 6, kC);
            ps2_stubs::sceVu0ClipScreen3(env.rdram.data(), &env.ctx, &env.runtime);
            t.Equals(getRegU32(&env.ctx, 2), 0xC0u, "ClipScreen3 should accumulate sticky zero and sign across all 3 vertices");
        });

        tc.Run("ClipScreen_matches_VU_sticky_subtraction_flags", [](TestCase &t)
        {
            VuEnv env;
            auto vu = std::make_unique<VU1Interpreter>(VU1Interpreter::Unit::VU0);
            auto gs = std::make_unique<GS>();
            uint32_t code[16]{};
            uint8_t data[16]{};
            for (unsigned pair = 0; pair < 8; ++pair)
                code[pair * 2 + 1] = 0x800002ffu; // I-bit NOP ignores the lower word.
            const auto sub = [](unsigned mask, unsigned fs, unsigned ft) {
                return 0x8000002cu | (mask << 21) | (ft << 16) | (fs << 11) | (4u << 6);
            };
            code[1] = sub(0xdu, 1u, 2u); // x, y, w minus zero
            code[3] = sub(0xcu, 3u, 1u); // 4096 minus x, y
            code[13] |= 0x40000000u;
            const uint32_t values[] = {
                0u, 0x80000000u, 1u, 0x80000001u, 0x007fffffu, 0x807fffffu,
                0x00800000u, 0x80800000u, 0x3f800000u, 0xbf800000u,
                0x457fffffu, 0x45800000u, 0x45800001u, 0xc5800000u,
                0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u,
                0x7fc00001u, 0xffc00001u
            };
            for (unsigned lane = 0; lane < 4; ++lane)
            {
                for (uint32_t bits : values)
                {
                    float v[4] = {100.0f, 200.0f, 300.0f, 1.0f};
                    v[lane] = std::bit_cast<float>(bits);
                    writeVec4(env, kA, v[0], v[1], v[2], v[3]);
                    SET_GPR_U32(&env.ctx, 4, kA);
                    ps2_stubs::sceVu0ClipScreen(env.rdram.data(), &env.ctx, &env.runtime);
                    vu->reset();
                    std::memcpy(vu->state().vf[1], v, sizeof(v));
                    vu->state().vf[3][0] = vu->state().vf[3][1] = 4096.0f;
                    vu->execute(reinterpret_cast<uint8_t *>(code), sizeof(code),
                                data, sizeof(data), *gs, nullptr, 0, 0, 0, 64);
                    t.Equals(getRegU32(&env.ctx, 2), vu->state().status & 0xc0u,
                             "screen clipping lane " + std::to_string(lane) +
                             " bits " + std::to_string(bits) + " HLE " +
                             std::to_string(getRegU32(&env.ctx, 2)) + " VU " +
                             std::to_string(vu->state().status & 0xc0u));
                }
            }
        });

        tc.Run("ClipAll_all_out_returns_1", [](TestCase &t)
        {
            VuEnv env;
            float ident[16]{};
            makeIdentity(ident);
            writeVec4(env, kA, -1.0f, -1.0f, 0.0f, 0.0f); // lo
            writeVec4(env, kB, 1.0f, 1.0f, 0.0f, 0.0f);   // hi
            writeMat4(env, kC, ident);
            writeVec4(env, kArr, 5.0f, 5.0f, 0.0f, 1.0f);
            writeVec4(env, kArr + 16u, -5.0f, -5.0f, 0.0f, 1.0f);
            SET_GPR_U32(&env.ctx, 4, kA);
            SET_GPR_U32(&env.ctx, 5, kB);
            SET_GPR_U32(&env.ctx, 6, kC);
            SET_GPR_U32(&env.ctx, 7, kArr);
            SET_GPR_U32(&env.ctx, 8, 2u);
            ps2_stubs::sceVu0ClipAll(env.rdram.data(), &env.ctx, &env.runtime);
            t.Equals(static_cast<int32_t>(getRegU32(&env.ctx, 2)), 1, "ClipAll should return 1 (cull) when every vertex is outside");
        });

        tc.Run("ClipAll_one_in_returns_0", [](TestCase &t)
        {
            VuEnv env;
            float ident[16]{};
            makeIdentity(ident);
            writeVec4(env, kA, -1.0f, -1.0f, 0.0f, 0.0f); // lo
            writeVec4(env, kB, 1.0f, 1.0f, 0.0f, 0.0f);   // hi
            writeMat4(env, kC, ident);
            writeVec4(env, kArr, 5.0f, 5.0f, 0.0f, 1.0f);
            writeVec4(env, kArr + 16u, 0.0f, 0.0f, 0.0f, 1.0f);
            SET_GPR_U32(&env.ctx, 4, kA);
            SET_GPR_U32(&env.ctx, 5, kB);
            SET_GPR_U32(&env.ctx, 6, kC);
            SET_GPR_U32(&env.ctx, 7, kArr);
            SET_GPR_U32(&env.ctx, 8, 2u);
            ps2_stubs::sceVu0ClipAll(env.rdram.data(), &env.ctx, &env.runtime);
            t.Equals(static_cast<int32_t>(getRegU32(&env.ctx, 2)), 0, "ClipAll should return 0 as soon as one vertex is inside");
        });

        tc.Run("ClipAll_w_scaling_homogeneous", [](TestCase &t)
        {
            VuEnv env;
            float ident[16]{};
            makeIdentity(ident);
            writeVec4(env, kA, -1.0f, -1.0f, 0.0f, 0.0f); // lo
            writeVec4(env, kB, 1.0f, 1.0f, 0.0f, 0.0f);   // hi
            writeMat4(env, kC, ident);
            // Vertex x=2 sits OUTSIDE the raw [-1,1] band but INSIDE the
            // homogeneous band [-w,w] = [-4,4] once scaled by w=4. With the
            // * tw factor this vertex is judged inside -> ClipAll returns 0;
            // without it the vertex is judged outside -> ClipAll returns 1.
            writeVec4(env, kArr, 2.0f, 0.0f, 0.0f, 4.0f);
            SET_GPR_U32(&env.ctx, 4, kA);
            SET_GPR_U32(&env.ctx, 5, kB);
            SET_GPR_U32(&env.ctx, 6, kC);
            SET_GPR_U32(&env.ctx, 7, kArr);
            SET_GPR_U32(&env.ctx, 8, 1u);
            ps2_stubs::sceVu0ClipAll(env.rdram.data(), &env.ctx, &env.runtime);
            t.Equals(static_cast<int32_t>(getRegU32(&env.ctx, 2)), 0,
                     "ClipAll must scale the lo/hi bounds by the vertex w (homogeneous guard planes)");
        });

        tc.Run("ViewScreenMatrix_zscale", [](TestCase &t)
        {
            VuEnv env;
            env.ctx.f[12] = 1.0f; // p0
            env.ctx.f[13] = 1.0f; // p1
            env.ctx.f[14] = 1.0f; // p2
            env.ctx.f[15] = 0.0f; // p3
            env.ctx.f[16] = 0.0f; // p4
            env.ctx.f[17] = 1.0f; // p5
            env.ctx.f[18] = 2.0f; // p6
            env.ctx.f[19] = 100.0f; // p7
            const float p8 = 200.0f;
            std::memcpy(getMemPtr(env.rdram.data(), kSp), &p8, sizeof(p8));
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 29, kSp);
            ps2_stubs::sceVu0ViewScreenMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float out[16]{};
            readMat4(env, kDst, out);
            t.IsTrue(nearlyEqual(out[14], 200.0f, 1e-2f), "ViewScreenMatrix zScale should follow the documented formula");
        });

        tc.Run("ViewScreenMatrix_denom_zero", [](TestCase &t)
        {
            VuEnv env;
            env.ctx.f[12] = 1.0f;
            env.ctx.f[13] = 1.0f;
            env.ctx.f[14] = 1.0f;
            env.ctx.f[15] = 0.0f;
            env.ctx.f[16] = 0.0f;
            env.ctx.f[17] = 1.0f;
            env.ctx.f[18] = 2.0f;
            env.ctx.f[19] = 50.0f; // p7 == p8 -> denom == 0
            const float p8 = 50.0f;
            std::memcpy(getMemPtr(env.rdram.data(), kSp), &p8, sizeof(p8));
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 29, kSp);
            ps2_stubs::sceVu0ViewScreenMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float out[16]{};
            readMat4(env, kDst, out);
            t.IsTrue(nearlyEqual(out[14], 0.0f) && nearlyEqual(out[10] /*unused row*/, 0.0f),
                     "ViewScreenMatrix should guard the near/far denominator against divide-by-zero");
        });

        tc.Run("DropShadow_directional_mode", [](TestCase &t)
        {
            VuEnv env;
            writeVec4(env, kA, 0.0f, 1.0f, 0.0f, 0.0f); // n
            env.ctx.f[12] = 1.0f; // lx
            env.ctx.f[13] = 0.0f; // ly
            env.ctx.f[14] = 0.0f; // lz
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, 1u); // mode != 0
            ps2_stubs::sceVu0DropShadowMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float out[16]{};
            readMat4(env, kDst, out);
            t.IsTrue(nearlyEqual(out[0], 1.0f), "DropShadowMatrix directional mode should include the diagonal (1-d) term");
        });

        tc.Run("DropShadow_point_mode", [](TestCase &t)
        {
            VuEnv env;
            writeVec4(env, kA, 1.0f, 0.0f, 0.0f, 0.0f); // n
            env.ctx.f[12] = 1.0f; // lx
            env.ctx.f[13] = 0.0f; // ly
            env.ctx.f[14] = 0.0f; // lz
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, 0u); // mode == 0
            ps2_stubs::sceVu0DropShadowMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float out[16]{};
            readMat4(env, kDst, out);
            t.IsTrue(nearlyEqual(out[0], 0.0f), "DropShadowMatrix point mode should subtract d before scaling by k");
        });

        tc.Run("VU0_fmac_flags_lanes_and_sticky", [](TestCase &t)
        {
            const float maxF = std::numeric_limits<float>::max();
            R5900Context ctx{};
            ctx.vu0_status = 0;
            ps2_vu0_add(&ctx, _mm_set_ps(-2.0f, maxF, 0.0f, -1.0f), _mm_set_ps(0.0f, maxF, 0.0f, 0.0f), 0xEu);
            t.Equals(ctx.vu0_mac_flags, 0x2084u, "VU0 MAC flags: y zero, x negative, z overflow, w masked out");
            t.Equals(static_cast<uint32_t>(ctx.vu0_status), 0x2CBu, "VU0 STATUS keeps live and sticky Z/S/O flags");

            ps2_vu0_add(&ctx, _mm_set1_ps(1.0f), _mm_setzero_ps(), 0xFu);
            t.Equals(ctx.vu0_mac_flags, 0u, "VU0 MAC flags clear for normal positive lanes");
            t.Equals(static_cast<uint32_t>(ctx.vu0_status), 0x2C0u, "VU0 STATUS sticky flags survive a clean result");

            R5900Context denorm{};
            denorm.vu0_status = 0;
            ps2_vu0_sub(&denorm, _mm_set_ps(0.0f, 0.0f, 0.0f, std::bit_cast<float>(0x80C00000u)),
                        _mm_set_ps(0.0f, 0.0f, 0.0f, std::bit_cast<float>(0x80800000u)), 0x8u);
            t.Equals(denorm.vu0_mac_flags, 0x888u, "VU0 denormal lane sets Z, S and U");
            t.Equals(static_cast<uint32_t>(denorm.vu0_status), 0x1C7u, "VU0 STATUS sticky copies for denormal lane");
        });

        tc.Run("VU0_sticky_product_and_div_flags", [](TestCase &t)
        {
            R5900Context ctx{};
            ctx.vu0_status = 0;
            ps2_vu0_product(&ctx, _mm_set1_ps(-1.0f), _mm_set1_ps(1.0f), 0x8u);
            t.Equals(static_cast<uint32_t>(ctx.vu0_status), 0x80u, "MADD product sets only the sticky S copy");

            R5900Context div{};
            div.vu0_status = 0;
            ps2_vu0_update_div_flags(&div, 0x20u);
            t.Equals(static_cast<uint32_t>(div.vu0_status), 0x820u, "VDIV divide-by-zero sets D and its sticky copy");
            ps2_vu0_update_div_flags(&div, 0u);
            t.Equals(static_cast<uint32_t>(div.vu0_status), 0x800u, "VDIV without an exception keeps the sticky D copy");
        });

        tc.Run("VU0_ftoi_truncates_and_saturates", [](TestCase &t)
        {
            int32_t out[4]{};
            _mm_storeu_si128(reinterpret_cast<__m128i *>(out), ps2_vu_ftoi(_mm_set_ps(-3e9f, 3e9f, -3.7f, 3.7f)));
            t.IsTrue(out[0] == 3 && out[1] == -3 && out[2] == INT32_MAX && out[3] == INT32_MIN,
                     "VFTOI should truncate toward zero and saturate positive overflow to INT32_MAX");
        });

        tc.Run("VU0_flags_preserve_existing_status", [](TestCase &t)
        {
            // Existing STATUS bits (live flags, I/D, sticky copies) must survive each update.
            // _mm_set_ps takes (w, z, y, x); dest bit3=x, bit2=y, bit1=z, bit0=w.
            R5900Context prodCtx{};
            prodCtx.vu0_status = 0x041;
            ps2_vu0_product(&prodCtx, _mm_set_ps(1.0f, 1.0f, -1.0f, 1.0f), _mm_set1_ps(1.0f), 0x4u);
            t.Equals(static_cast<uint32_t>(prodCtx.vu0_status), 0x0C1u,
                     "MADD product with y negative adds S and its sticky copy to existing STATUS");
            prodCtx.vu0_status = 0x041;
            ps2_vu0_product(&prodCtx, _mm_set_ps(1.0f, 1.0f, -1.0f, 1.0f), _mm_set1_ps(1.0f), 0x8u);
            t.Equals(static_cast<uint32_t>(prodCtx.vu0_status), 0x041u,
                     "MADD product masked to positive x keeps existing STATUS bits");

            R5900Context fmacCtx{};
            fmacCtx.vu0_status = 0xC30;
            ps2_vu0_add(&fmacCtx, _mm_set1_ps(1.0f), _mm_setzero_ps(), 0xFu);
            t.Equals(static_cast<uint32_t>(fmacCtx.vu0_status), 0xC30u,
                     "FMAC clean result keeps existing I/D and sticky bits");

            R5900Context divCtx{};
            divCtx.vu0_status = 0x3CF;
            ps2_vu0_update_div_flags(&divCtx, 0u);
            t.Equals(static_cast<uint32_t>(divCtx.vu0_status), 0x3CFu,
                     "VDIV without an exception keeps existing STATUS bits");

            int32_t ftoiMax[4]{}, ftoiEdge[4]{};
            _mm_storeu_si128(reinterpret_cast<__m128i *>(ftoiMax), ps2_vu_ftoi(_mm_set1_ps(2147483648.0f)));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(ftoiEdge), ps2_vu_ftoi(_mm_set1_ps(2147483520.0f)));
            t.IsTrue(ftoiMax[0] == INT32_MAX && ftoiMax[1] == INT32_MAX &&
                         ftoiMax[2] == INT32_MAX && ftoiMax[3] == INT32_MAX,
                     "VFTOI of 2^31 should saturate every lane to INT32_MAX");
            t.IsTrue(ftoiEdge[0] == 2147483520 && ftoiEdge[1] == 2147483520 &&
                         ftoiEdge[2] == 2147483520 && ftoiEdge[3] == 2147483520,
                     "VFTOI of 2147483520 (largest exact float below 2^31) should stay exact in every lane");
        });

        tc.Run("VU0_flag_math_saturates_and_flushes", [](TestCase &t)
        {
            const float maxF = std::numeric_limits<float>::max();
            const float minF = std::numeric_limits<float>::min();
            const float inf = std::numeric_limits<float>::infinity();
            // All lanes carry the same value in every row and the result is never masked by dest,
            // so x, y, z and w must match expectBits.
            const auto check = [&t](const char *name, __m128 got, uint32_t expectBits,
                                    const R5900Context &ctx, uint32_t expectMac, uint32_t expectStatus)
            {
                uint32_t lanes[4]{};
                std::memcpy(lanes, &got, sizeof(lanes));
                t.IsTrue(lanes[0] == expectBits && lanes[1] == expectBits && lanes[2] == expectBits && lanes[3] == expectBits,
                         std::string(name) + ": result bits");
                t.Equals(ctx.vu0_mac_flags, expectMac, std::string(name) + ": MAC");
                t.Equals(static_cast<uint32_t>(ctx.vu0_status), expectStatus, std::string(name) + ": STATUS");
            };

            { R5900Context c{}; check("sub(Inf, Inf)", ps2_vu0_sub(&c, _mm_set1_ps(inf), _mm_set1_ps(inf), 0xEu), 0x00000000u, c, 0x000Eu, 0x041u); }
            { R5900Context c{}; check("sub(NaN, NaN)", ps2_vu0_sub(&c, _mm_set1_ps(std::bit_cast<float>(0xFFC00001u)),
                                                                   _mm_set1_ps(std::bit_cast<float>(0xFFC00001u)), 0xEu), 0x00000000u, c, 0x000Eu, 0x041u); }
            { R5900Context c{}; check("add(M, M)", ps2_vu0_add(&c, _mm_set1_ps(maxF), _mm_set1_ps(maxF), 0xEu), 0x7F7FFFFFu, c, 0xE000u, 0x208u); }
            { R5900Context c{}; check("sub(-M, M)", ps2_vu0_sub(&c, _mm_set1_ps(-maxF), _mm_set1_ps(maxF), 0xEu), 0xFF7FFFFFu, c, 0xE0E0u, 0x28Au); }
            { R5900Context c{}; check("mul(FLT_MIN, 0.5)", ps2_vu0_mul(&c, _mm_set1_ps(minF), _mm_set1_ps(0.5f), 0xEu), 0x00000000u, c, 0x0E0Eu, 0x145u); }
            { R5900Context c{}; check("mul(-FLT_MIN, 0.5)", ps2_vu0_mul(&c, _mm_set1_ps(-minF), _mm_set1_ps(0.5f), 0xEu), 0x80000000u, c, 0x0EEEu, 0x1C7u); }
            { R5900Context c{}; check("mul(FLT_MIN, FLT_MIN)", ps2_vu0_mul(&c, _mm_set1_ps(minF), _mm_set1_ps(minF), 0xEu), 0x00000000u, c, 0x0E0Eu, 0x145u); }
            { R5900Context c{}; check("add(-denormal, -0.0)", ps2_vu0_add(&c, _mm_set1_ps(std::bit_cast<float>(0x80000001u)), _mm_set1_ps(-0.0f), 0xEu), 0x80000000u, c, 0x00EEu, 0x0C3u); }
            // dest 0xF: the w lane is checked too, through the MAC nibble 0x000F / 0xF000.
            { R5900Context c{}; check("sub(Inf, Inf) dest W", ps2_vu0_sub(&c, _mm_set1_ps(inf), _mm_set1_ps(inf), 0xFu), 0x00000000u, c, 0x000Fu, 0x041u); }
            { R5900Context c{}; check("add(M, M) dest W", ps2_vu0_add(&c, _mm_set1_ps(maxF), _mm_set1_ps(maxF), 0xFu), 0x7F7FFFFFu, c, 0xF000u, 0x208u); }
            // FLT_MAX + 2^74 is inside the double sum but below half a float ulp: it truncates to FLT_MAX without overflow.
            { R5900Context c{}; check("add(M, 2^74) truncates", ps2_vu0_add(&c, _mm_set1_ps(maxF), _mm_set1_ps(std::bit_cast<float>(0x64C00000u)), 0xEu), 0x7F7FFFFFu, c, 0u, 0u); }

            // MADD: the product saturates and only raises sticky flags, then the add sees +-FLT_MAX.
            R5900Context madd{};
            const __m128 product = ps2_vu0_product(&madd, _mm_set1_ps(maxF), _mm_set1_ps(2.0f), 0xEu);
            check("MADD product(M, 2)", product, 0x7F7FFFFFu, madd, 0u, 0x200u);
            check("MADD add(-M, product)", ps2_vu0_add(&madd, _mm_set1_ps(-maxF), product, 0xEu), 0u, madd, 0x000Eu, 0x241u);
        });

        tc.Run("VU0_flag_math_keeps_normal_results", [](TestCase &t)
        {
            std::mt19937 rng(20261216u);
            const auto normalBits = [&rng]() -> uint32_t {
                const uint32_t sign = (static_cast<uint32_t>(rng()) & 1u) << 31;
                const uint32_t exponent = (64u + static_cast<uint32_t>(rng()) % 126u) << 23;
                return sign | exponent | (static_cast<uint32_t>(rng()) & 0x7FFFFFu);
            };
            const auto same = [](__m128 x, __m128 y) {
                return _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_castps_si128(x), _mm_castps_si128(y)))) == 0xF;
            };
            unsigned mismatches = 0;
            for (unsigned i = 0; i < 10000; ++i)
            {
                uint32_t ab[4]{}, bb[4]{};
                for (unsigned lane = 0; lane < 4; ++lane)
                {
                    ab[lane] = normalBits();
                    bb[lane] = normalBits();
                }
                const __m128 a = _mm_castsi128_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(ab)));
                const __m128 b = _mm_castsi128_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(bb)));
                R5900Context ctx{};
                if (!same(ps2_vu0_add(&ctx, a, b, 0xFu), _mm_add_ps(a, b))) ++mismatches;
                if (!same(ps2_vu0_sub(&ctx, a, b, 0xFu), _mm_sub_ps(a, b))) ++mismatches;
                if (!same(ps2_vu0_mul(&ctx, a, b, 0xFu), _mm_mul_ps(a, b))) ++mismatches;
            }
            t.Equals(mismatches, 0u, "VU0 add/sub/mul in normal range must match SSE single precision bit for bit");
        });

        tc.Run("VU0_plain_math_saturates", [](TestCase &t)
        {
            // PS2_VADD/PS2_VSUB/PS2_VMUL: exponent-255 operands act as +-FLT_MAX and overflowing results saturate.
            const float maxF = std::numeric_limits<float>::max();
            const float inf = std::numeric_limits<float>::infinity();
            const auto sameLanes = [](__m128 got, uint32_t expectBits)
            {
                uint32_t lanes[4]{};
                std::memcpy(lanes, &got, sizeof(lanes));
                return lanes[0] == expectBits && lanes[1] == expectBits && lanes[2] == expectBits && lanes[3] == expectBits;
            };

            t.IsTrue(sameLanes(PS2_VADD(_mm_set1_ps(maxF), _mm_set1_ps(maxF)), 0x7F7FFFFFu),
                     "PS2_VADD overflow saturates to +FLT_MAX");
            t.IsTrue(sameLanes(PS2_VMUL(_mm_set1_ps(-maxF), _mm_set1_ps(maxF)), 0xFF7FFFFFu),
                     "PS2_VMUL overflow saturates to -FLT_MAX");
            t.IsTrue(sameLanes(PS2_VMUL(_mm_setzero_ps(), _mm_set1_ps(inf)), 0x00000000u),
                     "PS2_VMUL(0, +Inf) is +0");
            t.IsTrue(sameLanes(PS2_VSUB(_mm_set1_ps(inf), _mm_set1_ps(inf)), 0x00000000u),
                     "PS2_VSUB(+Inf, +Inf) is +0");
            t.IsTrue(sameLanes(PS2_VADD(_mm_set1_ps(inf), _mm_set1_ps(1.0f)), 0x7F7FFFFFu),
                     "PS2_VADD(+Inf, 1) saturates to +FLT_MAX");

            // x - x for NaN bit patterns and negative integers (0xFFFFFFFF is the int -1): both operands become +-FLT_MAX.
            const uint32_t xPatterns[] = {0xFFFFFFFFu, 0xFFFFFFFEu, 0x7FC00001u, 0xFF800000u, 0x7F800001u};
            for (const uint32_t pattern : xPatterns)
            {
                const __m128 x = _mm_set1_ps(std::bit_cast<float>(pattern));
                t.IsTrue(sameLanes(PS2_VSUB(x, x), 0x00000000u),
                         "PS2_VSUB(x, x) for a NaN or negative-integer pattern is +0");
            }

            // An overflowing product enters the sum as +-FLT_MAX, and an overflowing sum saturates as well.
            t.IsTrue(sameLanes(PS2_VADD(PS2_VMUL(_mm_set1_ps(maxF), _mm_set1_ps(2.0f)), _mm_set1_ps(maxF)), 0x7F7FFFFFu),
                     "PS2_VADD(M*2, M) saturates to +FLT_MAX");
            t.IsTrue(sameLanes(PS2_VADD(PS2_VMUL(_mm_set1_ps(-maxF), _mm_set1_ps(2.0f)), _mm_set1_ps(-maxF)), 0xFF7FFFFFu),
                     "PS2_VADD(-M*2, -M) saturates to -FLT_MAX");

            // Only the lanes that hold Inf/NaN or overflow change; the other lanes keep the plain SSE result.
            const __m128 mixA = _mm_setr_ps(inf, 2.0f, -inf, 1.5f);
            const __m128 mixB = _mm_setr_ps(0.0f, 3.0f, 0.0f, 2.0f);
            const __m128 mixResult = PS2_VMUL(mixA, mixB);
            uint32_t mixed[4]{};
            std::memcpy(mixed, &mixResult, sizeof(mixed));
            t.IsTrue(mixed[0] == 0x00000000u && mixed[1] == 0x40C00000u && mixed[2] == 0x80000000u && mixed[3] == 0x40400000u,
                     "PS2_VMUL mixed lanes: 0*Inf is +0, -Inf*0 is -0, finite lanes unchanged");
        });

        tc.Run("VU0_plain_math_keeps_normal_results", [](TestCase &t)
        {
            std::mt19937 rng(20261229u);
            const auto normalBits = [&rng]() -> uint32_t {
                const uint32_t sign = (static_cast<uint32_t>(rng()) & 1u) << 31;
                const uint32_t exponent = (64u + static_cast<uint32_t>(rng()) % 126u) << 23;
                return sign | exponent | (static_cast<uint32_t>(rng()) & 0x7FFFFFu);
            };
            const auto same = [](__m128 x, __m128 y) {
                return _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_castps_si128(x), _mm_castps_si128(y)))) == 0xF;
            };
            unsigned mismatches = 0;
            for (unsigned i = 0; i < 10000; ++i)
            {
                uint32_t ab[4]{}, bb[4]{};
                for (unsigned lane = 0; lane < 4; ++lane)
                {
                    ab[lane] = normalBits();
                    bb[lane] = normalBits();
                }
                const __m128 a = _mm_castsi128_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(ab)));
                const __m128 b = _mm_castsi128_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(bb)));
                if (!same(PS2_VADD(a, b), _mm_add_ps(a, b))) ++mismatches;
                if (!same(PS2_VSUB(a, b), _mm_sub_ps(a, b))) ++mismatches;
                if (!same(PS2_VMUL(a, b), _mm_mul_ps(a, b))) ++mismatches;
            }

            // Fixed values: zeros with both signs, unit and mixed signs, the smallest normal, and products below FLT_MAX.
            const float fixed[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.1f, 3.0e8f, -1.0e19f, 1.0e19f, std::numeric_limits<float>::min()};
            for (const float fa : fixed)
            {
                for (const float fb : fixed)
                {
                    const __m128 a = _mm_set1_ps(fa);
                    const __m128 b = _mm_set1_ps(fb);
                    if (!same(PS2_VADD(a, b), _mm_add_ps(a, b))) ++mismatches;
                    if (!same(PS2_VSUB(a, b), _mm_sub_ps(a, b))) ++mismatches;
                    if (!same(PS2_VMUL(a, b), _mm_mul_ps(a, b))) ++mismatches;
                }
            }
            t.Equals(mismatches, 0u, "VU plain add/sub/mul on normal values must match SSE single precision bit for bit");
        });

        tc.Run("sceVu0_stubs_saturate", [](TestCase &t)
        {
            // The VU0 stubs that saturate each product and each sum (Kernel/Stubs/VU.cpp): an Inf or NaN
            // lane comes out as +-FLT_MAX, and 0*Inf or Inf-Inf as +0. Compared bit for bit, since a
            // /fp:fast build may fold float comparisons.
            constexpr uint32_t kPosMax = 0x7F7FFFFFu;
            constexpr uint32_t kNegMax = 0xFF7FFFFFu;
            constexpr uint32_t kZero = 0x00000000u;
            const float maxF = std::numeric_limits<float>::max();
            const float inf = std::numeric_limits<float>::infinity();
            const float nanPos = std::bit_cast<float>(0x7FC00001u);
            const auto bitsOf = [](float f)
            {
                uint32_t b = 0;
                std::memcpy(&b, &f, sizeof(b));
                return b;
            };
            const auto checkLanes = [&t, &bitsOf](const float (&got)[4], const uint32_t (&want)[4], const char *stub)
            {
                for (unsigned lane = 0; lane < 4; ++lane)
                {
                    t.Equals(bitsOf(got[lane]), want[lane],
                             std::string(stub) + " lane " + std::to_string(lane) + " must saturate, not Inf/NaN");
                }
            };

            {
                VuEnv env;
                writeVec4(env, kA, maxF, inf, -maxF, 1.0f);
                writeVec4(env, kB, maxF, 1.0f, -maxF, -inf);
                SET_GPR_U32(&env.ctx, 4, kDst);
                SET_GPR_U32(&env.ctx, 5, kA);
                SET_GPR_U32(&env.ctx, 6, kB);
                ps2_stubs::sceVu0AddVector(env.rdram.data(), &env.ctx, &env.runtime);
                float out[4]{};
                readVec4f(env, kDst, out);
                checkLanes(out, {kPosMax, kPosMax, kNegMax, kNegMax}, "sceVu0AddVector");
            }

            {
                VuEnv env;
                writeVec4(env, kA, inf, 2.0f, maxF, 0.0f);
                writeVec4(env, kB, inf, 0.0f, -maxF, 0.0f);
                SET_GPR_U32(&env.ctx, 4, kDst);
                SET_GPR_U32(&env.ctx, 5, kA);
                SET_GPR_U32(&env.ctx, 6, kB);
                ps2_stubs::sceVu0SubVector(env.rdram.data(), &env.ctx, &env.runtime);
                float out[4]{};
                readVec4f(env, kDst, out);
                checkLanes(out, {kZero, 0x40000000u, kPosMax, kZero}, "sceVu0SubVector");
            }

            {
                VuEnv env;
                writeVec4(env, kA, inf, maxF, -maxF, 3.0f);
                env.ctx.f[12] = 2.0f;
                SET_GPR_U32(&env.ctx, 4, kDst);
                SET_GPR_U32(&env.ctx, 5, kA);
                ps2_stubs::sceVu0ScaleVector(env.rdram.data(), &env.ctx, &env.runtime);
                float out[4]{};
                readVec4f(env, kDst, out);
                checkLanes(out, {kPosMax, kPosMax, kNegMax, 0x40C00000u}, "sceVu0ScaleVector");
            }

            {
                // A zero scale makes 0*Inf and 0*NaN lanes +0 rather than NaN.
                VuEnv env;
                writeVec4(env, kA, inf, nanPos, 1.0f, 2.0f);
                env.ctx.f[12] = 0.0f;
                SET_GPR_U32(&env.ctx, 4, kDst);
                SET_GPR_U32(&env.ctx, 5, kA);
                ps2_stubs::sceVu0ScaleVector(env.rdram.data(), &env.ctx, &env.runtime);
                float out[4]{};
                readVec4f(env, kDst, out);
                checkLanes(out, {kZero, kZero, kZero, kZero}, "sceVu0ScaleVector (zero scale)");
            }

            {
                VuEnv env;
                writeVec4(env, kA, inf, maxF, 1.0f, 9.0f);
                env.ctx.f[12] = 2.0f;
                SET_GPR_U32(&env.ctx, 4, kDst);
                SET_GPR_U32(&env.ctx, 5, kA);
                ps2_stubs::sceVu0ScaleVectorXYZ(env.rdram.data(), &env.ctx, &env.runtime);
                float out[4]{};
                readVec4f(env, kDst, out);
                checkLanes(out, {kPosMax, kPosMax, 0x40000000u, 0x41100000u}, "sceVu0ScaleVectorXYZ");
            }

            {
                VuEnv env;
                writeVec4(env, kA, maxF, -maxF, inf, 1.0f);
                env.ctx.f[12] = 0.5f; // reciprocal 2
                SET_GPR_U32(&env.ctx, 4, kDst);
                SET_GPR_U32(&env.ctx, 5, kA);
                ps2_stubs::sceVu0DivVector(env.rdram.data(), &env.ctx, &env.runtime);
                float out[4]{};
                readVec4f(env, kDst, out);
                checkLanes(out, {kPosMax, kNegMax, kPosMax, 0x40000000u}, "sceVu0DivVector");
            }

            {
                // A zero divisor keeps the reciprocal at 0, so Inf and NaN lanes come out +0.
                VuEnv env;
                writeVec4(env, kA, inf, nanPos, 1.0f, inf);
                env.ctx.f[12] = 0.0f;
                SET_GPR_U32(&env.ctx, 4, kDst);
                SET_GPR_U32(&env.ctx, 5, kA);
                ps2_stubs::sceVu0DivVector(env.rdram.data(), &env.ctx, &env.runtime);
                float out[4]{};
                readVec4f(env, kDst, out);
                checkLanes(out, {kZero, kZero, kZero, kZero}, "sceVu0DivVector (zero divisor)");
            }

            {
                // Divisors with no reciprocal: NaN (both signs), +Inf, and FLT_MAX, whose reciprocal is denormal.
                // Every quotient is +0; XYZ still passes w through.
                const uint32_t badDivisors[] = {0x7FC00001u, 0xFFFFFFFFu, 0x7F800000u, 0x7F7FFFFFu};
                for (const uint32_t divBits : badDivisors)
                {
                    VuEnv env;
                    writeVec4(env, kA, maxF, inf, 1000.0f, 9.0f);
                    env.ctx.f[12] = std::bit_cast<float>(divBits);
                    SET_GPR_U32(&env.ctx, 4, kDst);
                    SET_GPR_U32(&env.ctx, 5, kA);
                    ps2_stubs::sceVu0DivVector(env.rdram.data(), &env.ctx, &env.runtime);
                    float out[4]{};
                    readVec4f(env, kDst, out);
                    checkLanes(out, {kZero, kZero, kZero, kZero}, "sceVu0DivVector (no reciprocal)");
                    ps2_stubs::sceVu0DivVectorXYZ(env.rdram.data(), &env.ctx, &env.runtime);
                    readVec4f(env, kDst, out);
                    checkLanes(out, {kZero, kZero, kZero, 0x41100000u}, "sceVu0DivVectorXYZ (no reciprocal)");
                }
            }

            {
                VuEnv env;
                writeVec4(env, kA, maxF, inf, 4.0f, 9.0f);
                env.ctx.f[12] = 0.5f;
                SET_GPR_U32(&env.ctx, 4, kDst);
                SET_GPR_U32(&env.ctx, 5, kA);
                ps2_stubs::sceVu0DivVectorXYZ(env.rdram.data(), &env.ctx, &env.runtime);
                float out[4]{};
                readVec4f(env, kDst, out);
                checkLanes(out, {kPosMax, kPosMax, 0x41000000u, 0x41100000u}, "sceVu0DivVectorXYZ");
            }

            {
                VuEnv env;
                writeVec4(env, kA, maxF, maxF, 0.0f, 99.0f);
                writeVec4(env, kB, 2.0f, 2.0f, 1.0f, 99.0f);
                SET_GPR_U32(&env.ctx, 4, kA);
                SET_GPR_U32(&env.ctx, 5, kB);
                ps2_stubs::sceVu0InnerProduct(env.rdram.data(), &env.ctx, &env.runtime);
                t.Equals(bitsOf(env.ctx.f[0]), kPosMax, "sceVu0InnerProduct float result must saturate");
                t.Equals(getRegU32(&env.ctx, 2), kPosMax, "sceVu0InnerProduct return bits must saturate");
            }

            {
                // The squares saturate to FLT_MAX, so len = sqrt(FLT_MAX) rounds to 0x5F7FFFFF. Its reciprocal is one ulp
                // above 2^-64, and FLT_MAX times that reciprocal rounds to 2^64 (0x5F800000) in x and y.
                VuEnv env;
                writeVec4(env, kA, maxF, maxF, 0.0f, 1.0f);
                SET_GPR_U32(&env.ctx, 4, kDst);
                SET_GPR_U32(&env.ctx, 5, kA);
                ps2_stubs::sceVu0Normalize(env.rdram.data(), &env.ctx, &env.runtime);
                float out[4]{};
                readVec4f(env, kDst, out);
                t.Equals(bitsOf(out[0]), 0x5F800000u, "sceVu0Normalize x must be 2^64 when the squares overflow");
                t.Equals(bitsOf(out[1]), 0x5F800000u, "sceVu0Normalize y must be 2^64 when the squares overflow");
                t.Equals(bitsOf(out[2]), kZero, "sceVu0Normalize z must be +0 for a zero z input");
                t.Equals(bitsOf(out[3]), kZero, "sceVu0Normalize must write w as +0");
            }

            {
                VuEnv env;
                writeVec4(env, kA, inf, maxF, 0.0f, 1.0f);
                writeVec4(env, kB, 0.0f, 0.0f, 0.0f, 0.0f);
                env.ctx.f[12] = 2.0f; // 1 - t = -1
                SET_GPR_U32(&env.ctx, 4, kDst);
                SET_GPR_U32(&env.ctx, 5, kA);
                SET_GPR_U32(&env.ctx, 6, kB);
                ps2_stubs::sceVu0InterVector(env.rdram.data(), &env.ctx, &env.runtime);
                float out[4]{};
                readVec4f(env, kDst, out);
                checkLanes(out, {kPosMax, kPosMax, kZero, 0x40000000u}, "sceVu0InterVector");
            }

            {
                VuEnv env;
                writeVec4(env, kA, inf, maxF, 0.0f, 1.0f);
                writeVec4(env, kB, 0.0f, 0.0f, 0.0f, 0.0f);
                env.ctx.f[12] = 2.0f; // 1 - t = -1
                SET_GPR_U32(&env.ctx, 4, kDst);
                SET_GPR_U32(&env.ctx, 5, kA);
                SET_GPR_U32(&env.ctx, 6, kB);
                ps2_stubs::sceVu0InterVectorXYZ(env.rdram.data(), &env.ctx, &env.runtime);
                float out[4]{};
                readVec4f(env, kDst, out);
                checkLanes(out, {kPosMax, kPosMax, kZero, 0x3F800000u}, "sceVu0InterVectorXYZ");
            }

            {
                VuEnv env;
                float src[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, maxF, -maxF, inf, 1};
                writeMat4(env, kA, src);
                writeVec4(env, kB, maxF, -maxF, 1.0f, 0.0f);
                SET_GPR_U32(&env.ctx, 4, kDst);
                SET_GPR_U32(&env.ctx, 5, kA);
                SET_GPR_U32(&env.ctx, 6, kB);
                ps2_stubs::sceVu0TransMatrix(env.rdram.data(), &env.ctx, &env.runtime);
                float out[16]{};
                readMat4(env, kDst, out);
                t.Equals(bitsOf(out[12]), kPosMax, "sceVu0TransMatrix translation x must saturate");
                t.Equals(bitsOf(out[13]), kNegMax, "sceVu0TransMatrix translation y must saturate");
                t.Equals(bitsOf(out[14]), kPosMax, "sceVu0TransMatrix translation z (Inf + 1) must saturate");
            }

            {
                // Column 0 products: FLT_MAX*1, FLT_MAX*1, Inf*0 (+0), -Inf*0 (-0); the sum saturates.
                VuEnv env;
                float m[16]{};
                m[0] = maxF;
                m[4] = maxF;
                m[8] = inf;
                m[12] = -inf;
                writeMat4(env, kA, m);
                writeVec4(env, kB, 1.0f, 1.0f, 0.0f, 0.0f);
                SET_GPR_U32(&env.ctx, 4, kDst);
                SET_GPR_U32(&env.ctx, 5, kA);
                SET_GPR_U32(&env.ctx, 6, kB);
                ps2_stubs::sceVu0ApplyMatrix(env.rdram.data(), &env.ctx, &env.runtime);
                float out[4]{};
                readVec4f(env, kDst, out);
                checkLanes(out, {kPosMax, kZero, kZero, kZero}, "sceVu0ApplyMatrix");
            }

            {
                // Translation -(t . R row) with t.x = FLT_MAX and R[0][0] = 2 overflows the first product.
                VuEnv env;
                float in[16]{};
                makeIdentity(in);
                in[0] = 2.0f;
                in[12] = maxF;
                writeMat4(env, kA, in);
                SET_GPR_U32(&env.ctx, 4, kDst);
                SET_GPR_U32(&env.ctx, 5, kA);
                ps2_stubs::sceVu0InversMatrix(env.rdram.data(), &env.ctx, &env.runtime);
                float out[16]{};
                readMat4(env, kDst, out);
                t.Equals(bitsOf(out[12]), kNegMax, "sceVu0InversMatrix translation -(t.R) must saturate to -FLT_MAX");
            }

            {
                // Every product is FLT_MAX, so each of the four sums per entry overflows and saturates.
                VuEnv env;
                float ones[16]{};
                float maxes[16]{};
                std::fill(std::begin(ones), std::end(ones), 1.0f);
                std::fill(std::begin(maxes), std::end(maxes), maxF);
                writeMat4(env, kA, ones);
                writeMat4(env, kB, maxes);
                SET_GPR_U32(&env.ctx, 4, kDst);
                SET_GPR_U32(&env.ctx, 5, kA);
                SET_GPR_U32(&env.ctx, 6, kB);
                ps2_stubs::sceVu0MulMatrix(env.rdram.data(), &env.ctx, &env.runtime);
                float out[16]{};
                readMat4(env, kDst, out);
                bool allSaturate = true;
                for (unsigned i = 0; i < 16; ++i)
                {
                    allSaturate = allSaturate && bitsOf(out[i]) == kPosMax;
                }
                t.IsTrue(allSaturate, "sceVu0MulMatrix sums of overflowing products must saturate to +FLT_MAX");
            }

            {
                // A zero A and an all +Inf B: each product is 0*Inf, which saturates to +0, and sums of +0 stay +0.
                VuEnv env;
                float zeros[16]{};
                float infs[16]{};
                std::fill(std::begin(infs), std::end(infs), inf);
                writeMat4(env, kA, zeros);
                writeMat4(env, kB, infs);
                SET_GPR_U32(&env.ctx, 4, kDst);
                SET_GPR_U32(&env.ctx, 5, kA);
                SET_GPR_U32(&env.ctx, 6, kB);
                ps2_stubs::sceVu0MulMatrix(env.rdram.data(), &env.ctx, &env.runtime);
                float out[16]{};
                readMat4(env, kDst, out);
                bool allZero = true;
                for (unsigned i = 0; i < 16; ++i)
                {
                    allZero = allZero && bitsOf(out[i]) == kZero;
                }
                t.IsTrue(allZero, "sceVu0MulMatrix of a zero A and an all +Inf B must give 16 +0 entries");
            }

            {
                // RotMatrix composes through mulVuMatrix: at pi/4, cs*x + (-sn)*y overflows for x = -y = FLT_MAX.
                VuEnv env;
                float src[16]{};
                src[0] = maxF;
                src[1] = -maxF;
                writeMat4(env, kA, src);
                env.ctx.f[12] = 0.78539816f;
                SET_GPR_U32(&env.ctx, 4, kDst);
                SET_GPR_U32(&env.ctx, 5, kA);
                ps2_stubs::sceVu0RotMatrixZ(env.rdram.data(), &env.ctx, &env.runtime);
                float out[16]{};
                readMat4(env, kDst, out);
                t.Equals(bitsOf(out[0]), kPosMax, "sceVu0RotMatrixZ row sum must saturate through mulVuMatrix");
            }

            {
                // w = NaN*v3 has no reciprocal, so the perspective divide gives 0 and x, y, z come out 0.
                VuEnv env;
                float ident[16]{};
                makeIdentity(ident);
                ident[15] = nanPos;
                writeMat4(env, kA, ident);
                writeVec4(env, kB, 32.0f, 64.0f, 16.0f, 2.0f);
                SET_GPR_U32(&env.ctx, 4, kDst);
                SET_GPR_U32(&env.ctx, 5, kA);
                SET_GPR_U32(&env.ctx, 6, kB);
                SET_GPR_U32(&env.ctx, 7, 0u);
                ps2_stubs::sceVu0RotTransPers(env.rdram.data(), &env.ctx, &env.runtime);
                int32_t out[4]{};
                readVec4i(env, kDst, out);
                t.IsTrue(out[0] == 0 && out[1] == 0 && out[2] == 0,
                         "sceVu0RotTransPers with a NaN w term must give 0 for x, y and z");
            }
        });

        tc.Run("DropShadow_saturates_and_keeps_zero_and_normal_results", [](TestCase &t)
        {
            // The drop-shadow stub (Kernel/Stubs/VU.cpp) saturates every product and sum, so no computed lane is Inf or NaN.
            // Raw copies of inputs (out[3] = lx in mode 1, for example) may still hold Inf.
            // Lanes are checked by bit pattern, since a zero lane may be +0 or -0.
            const float maxF = std::numeric_limits<float>::max();
            const float inf = std::numeric_limits<float>::infinity();
            const float nanPos = std::bit_cast<float>(0x7FC00001u);
            const auto bitsOf = [](float f)
            {
                uint32_t b = 0;
                std::memcpy(&b, &f, sizeof(b));
                return b;
            };
            const auto isZeroBits = [&bitsOf](float f)
            {
                return (bitsOf(f) & 0x7FFFFFFFu) == 0u;
            };
            const auto isNaNBits = [&bitsOf](float f)
            {
                const uint32_t b = bitsOf(f);
                return (b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0u;
            };
            // Runs sceVu0DropShadowMatrix with l = (lx, ly, lz) and n = (nx, ny, nz, 0), then reads the matrix back.
            const auto runDropShadow = [](float lx, float ly, float lz, float nx, float ny, float nz, uint32_t mode, float (&out)[16])
            {
                VuEnv env;
                writeVec4(env, kA, nx, ny, nz, 0.0f);
                env.ctx.f[12] = lx;
                env.ctx.f[13] = ly;
                env.ctx.f[14] = lz;
                SET_GPR_U32(&env.ctx, 4, kDst);
                SET_GPR_U32(&env.ctx, 5, kA);
                SET_GPR_U32(&env.ctx, 6, mode);
                ps2_stubs::sceVu0DropShadowMatrix(env.rdram.data(), &env.ctx, &env.runtime);
                readMat4(env, kDst, out);
            };

            {
                // Mode 0 with an overflowing d: the naive d is Inf (maxF*2), NaN (NaN*1) or -Inf (-maxF*2).
                // d saturates to +-FLT_MAX and its reciprocal is denormal, so k is +0: [0..14] are zero and [15] is 1.
                const float lxs[] = {maxF, nanPos, -maxF};
                const float nxs[] = {2.0f, 1.0f, 2.0f};
                for (unsigned c = 0; c < 3; ++c)
                {
                    float out[16]{};
                    runDropShadow(lxs[c], 0.0f, 0.0f, nxs[c], 0.0f, 0.0f, 0u, out);
                    bool zeros = true;
                    for (unsigned i = 0; i < 15; ++i)
                    {
                        zeros = zeros && isZeroBits(out[i]);
                    }
                    t.IsTrue(zeros && bitsOf(out[15]) == 0x3F800000u,
                             "DropShadowMatrix mode 0 with an overflowing d should give zeros and [15] = 1");
                }
            }

            {
                // Mode 1 with lx = Inf: lx*nx saturates to FLT_MAX, so d = FLT_MAX and no lane is NaN.
                float out[16]{};
                runDropShadow(inf, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1u, out);
                bool anyNaN = false;
                for (unsigned i = 0; i < 16; ++i)
                {
                    anyNaN = anyNaN || isNaNBits(out[i]);
                }
                t.IsTrue(!anyNaN, "DropShadowMatrix mode 1 with an Inf light should not produce NaN");
            }

            {
                // d == 0 in mode 0: the reciprocal is 0, so k must be +0 and not -0. With n = (-1, 0, 0), out[12] = k * 1.
                float out[16]{};
                runDropShadow(0.0f, 0.0f, 0.0f, -1.0f, 0.0f, 0.0f, 0u, out);
                t.Equals(bitsOf(out[12]), 0u, "DropShadowMatrix mode 0 with d == 0 should use k = +0");
            }

            {
                // Exact normal case: l = (2, 4, 0.5), n = (1, 0.25, 2), d = 4, so in mode 0 k = -1/d = -0.25.
                float out[16]{};
                runDropShadow(2.0f, 4.0f, 0.5f, 1.0f, 0.25f, 2.0f, 0u, out);
                const float want[16] = {
                    0.5f, -0.125f, -1.0f, 0.0f,
                    -1.0f, 0.75f, -2.0f, 0.0f,
                    -0.125f, -0.03125f, 0.75f, 0.0f,
                    0.25f, 0.0625f, 0.5f, 1.0f,
                };
                bool same = true;
                for (unsigned i = 0; i < 16; ++i)
                {
                    same = same && nearlyEqual(out[i], want[i]);
                }
                t.IsTrue(same, "DropShadowMatrix mode 0 should match the hand-computed matrix on normal inputs");
            }

            {
                // The same inputs in mode 1: k = 1 - d = -3, so the diagonal is l*n + k and [15] = -d = -4.
                float out[16]{};
                runDropShadow(2.0f, 4.0f, 0.5f, 1.0f, 0.25f, 2.0f, 1u, out);
                t.IsTrue(nearlyEqual(out[0], -1.0f) && nearlyEqual(out[5], -2.0f) &&
                             nearlyEqual(out[10], -2.0f) && nearlyEqual(out[15], -4.0f),
                         "DropShadowMatrix mode 1 should keep the diagonal l*n + (1-d) and [15] = -d");
            }
        });

        tc.Run("RotTransPers_saturates_like_VFTOI", [](TestCase &t)
        {
            // rotTransPersOne (Kernel/Stubs/VU.cpp) converts its four lanes with ps2_vu_ftoi, like VFTOI: a positive
            // overflow or NaN gives INT32_MAX, a negative overflow gives INT32_MIN, and Inf*0 becomes +0 before the convert.
            const float inf = std::numeric_limits<float>::infinity();
            const float nanPos = std::bit_cast<float>(0x7FC00001u);
            const int32_t intMax = std::numeric_limits<int32_t>::max();
            const int32_t intMin = std::numeric_limits<int32_t>::min();
            // Runs sceVu0RotTransPers with a zero flag (full FTOI4) on matrix m and vertex (x, y, z, w).
            const auto runRotTrans = [](const float (&m)[16], float x, float y, float z, float w, int32_t (&out)[4])
            {
                VuEnv env;
                writeMat4(env, kA, m);
                writeVec4(env, kB, x, y, z, w);
                SET_GPR_U32(&env.ctx, 4, kDst);
                SET_GPR_U32(&env.ctx, 5, kA);
                SET_GPR_U32(&env.ctx, 6, kB);
                SET_GPR_U32(&env.ctx, 7, 0u);
                ps2_stubs::sceVu0RotTransPers(env.rdram.data(), &env.ctx, &env.runtime);
                readVec4i(env, kDst, out);
            };
            float ident[16]{};
            makeIdentity(ident);

            {
                // Identity: x = 3e8 and y = -3e8 overflow after the x16 scale. z = 0 and w = 1 give 0 and 16.
                int32_t out[4]{};
                runRotTrans(ident, 3e8f, -3e8f, 0.0f, 1.0f, out);
                t.IsTrue(out[0] == intMax && out[1] == intMin && out[2] == 0 && out[3] == 16,
                         "RotTransPers should saturate overflowing x/y to INT32_MAX/INT32_MIN like VFTOI");
            }

            {
                // m[15] = NaN makes w = NaN*2 = FLT_MAX. Its reciprocal is denormal, so x, y, z are 0 and w is INT32_MAX.
                float m[16]{};
                makeIdentity(m);
                m[15] = nanPos;
                int32_t out[4]{};
                runRotTrans(m, 32.0f, 64.0f, 16.0f, 2.0f, out);
                t.IsTrue(out[0] == 0 && out[1] == 0 && out[2] == 0 && out[3] == intMax,
                         "RotTransPers with a NaN w term should give 0 for x, y, z and INT32_MAX for w");
            }

            {
                // m[4] = Inf times y = 0 becomes +0 instead of NaN: x = (32 * 1 + 0) / 2 * 16 = 256.
                float m[16]{};
                makeIdentity(m);
                m[4] = inf;
                int32_t out[4]{};
                runRotTrans(m, 32.0f, 0.0f, 16.0f, 2.0f, out);
                t.IsTrue(out[0] == 256 && out[1] == 0 && out[2] == 128 && out[3] == 32,
                         "RotTransPers should turn Inf*0 into +0 rather than NaN");
            }

            {
                // x = Inf with w = 0: x saturates to FLT_MAX and the reciprocal of w is 0, so every lane is 0.
                int32_t out[4]{};
                runRotTrans(ident, inf, 5.0f, 5.0f, 0.0f, out);
                t.IsTrue(out[0] == 0 && out[1] == 0 && out[2] == 0 && out[3] == 0,
                         "RotTransPers with x = Inf and w = 0 should give zeros");
            }
        });

        tc.Run("VU0_flag_math_matches_VU0_interpreter", [](TestCase &t)
        {
            auto vu = std::make_unique<VU1Interpreter>(VU1Interpreter::Unit::VU0);
            auto gs = std::make_unique<GS>();
            const uint32_t edges[] = {
                0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007fffffu, 0x00800000u,
                0x80800000u, 0x00c00000u, 0x80c00000u, 0x3f800000u, 0xbf800000u, 0x4b800000u,
                0x7f000000u, 0x7f7ffffeu, 0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u,
                0x7fc00001u, 0xffc00001u
            };
            const uint32_t ftSpecial[] = {0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u, 0x00000001u, 0x80000001u};
            const char *const opNames[] = {"ADD", "SUB", "MUL", "MADD", "MSUB", "OPMSUB"};
            const uint32_t opCodes[] = {0x28u, 0x2Cu, 0x2Au, 0x29u, 0x2Du, 0x2Eu};
            constexpr unsigned kSamples = 2000;
            constexpr unsigned kEdgeCount = sizeof(edges) / sizeof(edges[0]);

            std::mt19937 rng(0xD08u);
            const auto rand32 = [&rng]() { return static_cast<uint32_t>(rng()); };
            const auto intLane = [&rand32]() {
                return std::bit_cast<uint32_t>(static_cast<float>(static_cast<int>(rand32() % 201u) - 100));
            };
            const auto edgeOrRandom = [&rand32, &edges]() -> uint32_t {
                return (rand32() & 1u) ? edges[rand32() % kEdgeCount] : rand32();
            };
            const auto edgeOrInt = [&rand32, &edges, &intLane]() -> uint32_t {
                return (rand32() & 1u) ? edges[rand32() % kEdgeCount] : intLane();
            };
            const auto load = [](const uint32_t (&b)[4]) {
                return _mm_set_ps(std::bit_cast<float>(b[3]), std::bit_cast<float>(b[2]),
                                  std::bit_cast<float>(b[1]), std::bit_cast<float>(b[0]));
            };
            // Same ULP rule as the screen-clip test: truncation vs round-to-nearest may differ by 1.
            const auto closeEnough = [](uint32_t a, uint32_t b) {
                if (a == b) return true;
                if (((a ^ b) & 0x80000000u) != 0) return false;
                return (a > b ? a - b : b - a) == 1u;
            };

            for (unsigned opIndex = 0; opIndex < 6; ++opIndex)
            {
                uint32_t code[16]{};
                uint8_t data[16]{};
                for (unsigned pair = 0; pair < 8; ++pair)
                    code[pair * 2 + 1] = 0x800002ffu; // I-bit NOP ignores the lower word.
                // dest (bits 21-24) is filled in per sample below.
                const uint32_t lowerBase = 0x80000000u | (2u << 16) | (1u << 11) | (4u << 6) | opCodes[opIndex];
                code[13] |= 0x40000000u;

                const bool product = opIndex >= 3;
                unsigned vfMismatch = 0;
                unsigned statusMismatch = 0;
                unsigned macMismatch = 0;
                for (unsigned sample = 0; sample < kSamples; ++sample)
                {
                    const bool evenSample = (sample % 2) == 0;
                    // ADD/SUB/MUL/MADD/MSUB rotate dest through 1..15 (bit 3=x, 2=y, 1=z, 0=w); OPMSUB keeps 0xE.
                    const uint32_t destMask = opIndex < 5 ? 1u + (sample % 15u) : 0xEu;
                    code[1] = lowerBase | (destMask << 21);
                    uint32_t fs[4]{}, ft[4]{}, acc[4]{};
                    for (unsigned lane = 0; lane < 4; ++lane)
                    {
                        acc[lane] = edgeOrRandom();
                        if (!product)
                        {
                            fs[lane] = edgeOrRandom();
                            ft[lane] = edgeOrRandom();
                        }
                        else if (evenSample)
                        {
                            fs[lane] = edgeOrInt();
                            acc[lane] = edgeOrInt();
                            ft[lane] = ftSpecial[rand32() % 6u];
                        }
                        else
                        {
                            fs[lane] = intLane();
                            ft[lane] = intLane();
                            acc[lane] = intLane();
                        }
                    }

                    vu->reset();
                    std::memcpy(vu->state().vf[1], fs, sizeof(fs));
                    std::memcpy(vu->state().vf[2], ft, sizeof(ft));
                    std::memcpy(vu->state().acc, acc, sizeof(acc));
                    vu->execute(reinterpret_cast<uint8_t *>(code), sizeof(code), data, sizeof(data), *gs, nullptr, 0, 0, 0, 64);

                    const __m128 vfs = load(fs);
                    const __m128 vft = load(ft);
                    const __m128 vacc = load(acc);
                    R5900Context hc{};
                    __m128 expected = _mm_setzero_ps();
                    switch (opIndex)
                    {
                    case 0: expected = ps2_vu0_add(&hc, vfs, vft, destMask); break;
                    case 1: expected = ps2_vu0_sub(&hc, vfs, vft, destMask); break;
                    case 2: expected = ps2_vu0_mul(&hc, vfs, vft, destMask); break;
                    case 3: expected = ps2_vu0_add(&hc, vacc, ps2_vu0_product(&hc, vfs, vft, destMask), destMask); break;
                    case 4: expected = ps2_vu0_sub(&hc, vacc, ps2_vu0_product(&hc, vfs, vft, destMask), destMask); break;
                    default:
                        // OPMSUB: acc - fs.yzx * ft.zxy, as in the interpreter.
                        expected = ps2_vu0_sub(&hc, vacc,
                                               ps2_vu0_product(&hc, _mm_shuffle_ps(vfs, vfs, _MM_SHUFFLE(3, 0, 2, 1)),
                                                               _mm_shuffle_ps(vft, vft, _MM_SHUFFLE(3, 1, 0, 2)), 0xEu),
                                               0xEu);
                        break;
                    }

                    float want[4]{};
                    _mm_storeu_ps(want, expected);
                    for (unsigned lane = 0; lane < 4; ++lane)
                    {
                        if ((destMask & (8u >> lane)) == 0)
                            continue; // only the dest lanes are written; lane 3 is w
                        const uint32_t gotBits = std::bit_cast<uint32_t>(vu->state().vf[4][lane]);
                        const uint32_t wantBits = std::bit_cast<uint32_t>(want[lane]);
                        if (!closeEnough(gotBits, wantBits))
                            ++vfMismatch;
                    }
                    if (static_cast<uint32_t>(hc.vu0_status) != vu->state().status)
                        ++statusMismatch;
                    if (static_cast<uint32_t>(hc.vu0_mac_flags) != vu->state().mac)
                        ++macMismatch;
                }

                const std::string op = opNames[opIndex];
                t.Equals(vfMismatch, 0u, "VU0 " + op + " result lanes must match the VU0 interpreter");
                t.Equals(statusMismatch, 0u, "VU0 " + op + " STATUS must match the VU0 interpreter");
                t.Equals(macMismatch, 0u, "VU0 " + op + " MAC flags must match the VU0 interpreter");
            }
        });

        tc.Run("COP1_R5900_saturation", [](TestCase &t)
        {
            const float negSqrt = FPU_SQRT_S(-4.0f);
            t.IsTrue(std::isfinite(negSqrt) && nearlyEqual(negSqrt, 2.0f),
                     "FPU_SQRT_S computes sqrt(|ft|) without NaN");

            uint32_t fcr31 = 0;
            const float divZeroPos = ps2_fpu_div_s(5.0f, 0.0f, &fcr31);
            t.IsTrue(std::isfinite(divZeroPos) && divZeroPos > 3.0e38f && (fcr31 & 0x100000u) != 0,
                     "ps2_fpu_div_s by +0 saturates to +FLT_MAX and sets DZ");

            fcr31 = 0;
            const float divZeroNeg = ps2_fpu_div_s(-5.0f, 0.0f, &fcr31);
            t.IsTrue(std::isfinite(divZeroNeg) && divZeroNeg < -3.0e38f && (fcr31 & 0x100000u) != 0,
                     "ps2_fpu_div_s by +0 with negative numerator saturates to -FLT_MAX");

            const float divZeroBothZero = ps2_fpu_div_s(0.0f, 0.0f, &fcr31);
            t.IsTrue(std::isfinite(divZeroBothZero), "0.0f / 0.0f never produces NaN");

            const float rsqrtNeg = ps2_fpu_rsqrt_s(6.0f, -9.0f, &fcr31);
            t.IsTrue(std::isfinite(rsqrtNeg) && nearlyEqual(rsqrtNeg, 2.0f),
                     "ps2_fpu_rsqrt_s uses |ft| without NaN");

            const float rsqrtZero = ps2_fpu_rsqrt_s(-1.0f, 0.0f, &fcr31);
            t.IsTrue(std::isfinite(rsqrtZero) && rsqrtZero < -3.0e38f,
                     "ps2_fpu_rsqrt_s by 0 saturates to +-FLT_MAX");

            // FPU_ADD_S/FPU_SUB_S/FPU_MUL_S saturate overflow to +-FLT_MAX (never Inf) and leave normal results unchanged.
            auto floatBits = [](float f)
            {
                return std::bit_cast<uint32_t>(f);
            };

            const float fltMax = std::numeric_limits<float>::max();
            t.Equals(floatBits(FPU_MUL_S(fltMax, fltMax)), floatBits(fltMax),
                     "FPU_MUL_S(FLT_MAX, FLT_MAX) saturates to +FLT_MAX");
            t.Equals(floatBits(FPU_MUL_S(-fltMax, fltMax)), floatBits(-fltMax),
                     "FPU_MUL_S(-FLT_MAX, FLT_MAX) saturates to -FLT_MAX");
            t.Equals(floatBits(FPU_ADD_S(fltMax, fltMax)), floatBits(fltMax),
                     "FPU_ADD_S(FLT_MAX, FLT_MAX) saturates to +FLT_MAX");
            t.Equals(floatBits(FPU_ADD_S(-fltMax, -fltMax)), floatBits(-fltMax),
                     "FPU_ADD_S(-FLT_MAX, -FLT_MAX) saturates to -FLT_MAX");
            t.Equals(floatBits(FPU_SUB_S(fltMax, -fltMax)), floatBits(fltMax),
                     "FPU_SUB_S(FLT_MAX, -FLT_MAX) saturates to +FLT_MAX");
            t.Equals(floatBits(FPU_SUB_S(-fltMax, fltMax)), floatBits(-fltMax),
                     "FPU_SUB_S(-FLT_MAX, FLT_MAX) saturates to -FLT_MAX");

            // u = 0/0 saturates to +FLT_MAX, so u*u would be Inf and 0*Inf NaN without the saturation on MUL.
            const float zeroDivZeroSat = ps2_fpu_div_s(0.0f, 0.0f, nullptr);
            const float zeroTimesSquared = FPU_MUL_S(0.0f, FPU_MUL_S(zeroDivZeroSat, zeroDivZeroSat));
            t.Equals(floatBits(zeroTimesSquared), floatBits(0.0f),
                     "FPU_MUL_S(0, FPU_MUL_S(u, u)) with u = 0/0 is +0");

            t.Equals(floatBits(FPU_ADD_S(1.5f, 2.25f)), floatBits(1.5f + 2.25f),
                     "FPU_ADD_S on normal values is bit-identical to IEEE add");
            t.Equals(floatBits(FPU_SUB_S(5.0f, 0.1f)), floatBits(5.0f - 0.1f),
                     "FPU_SUB_S on normal values is bit-identical to IEEE sub");
            t.Equals(floatBits(FPU_MUL_S(-3.0f, 0.1f)), floatBits(-3.0f * 0.1f),
                     "FPU_MUL_S on normal values is bit-identical to IEEE mul");
            t.Equals(floatBits(FPU_MUL_S(1.0e30f, 3.0e8f)), floatBits(1.0e30f * 3.0e8f),
                     "FPU_MUL_S just below FLT_MAX is bit-identical to IEEE mul");

            // Inf and NaN operands never reach the R5900 result: each is limited to +-FLT_MAX (sign kept) before the
            // operation, so 0*Inf and Inf-Inf give +0 and a NaN operand gives +-FLT_MAX. The expectations are fixed bits,
            // independent of the host NaN sign. Operands are volatile so the operation runs at run time, not folded.
            volatile float zeroIn = 0.0f;
            volatile float infIn = std::numeric_limits<float>::infinity();
            t.Equals(floatBits(FPU_MUL_S(zeroIn, infIn)), 0x00000000u,
                     "FPU_MUL_S(0, +Inf) is +0");
            t.Equals(floatBits(FPU_SUB_S(infIn, infIn)), 0x00000000u,
                     "FPU_SUB_S(+Inf, +Inf) is +0");

            volatile float nanPosIn = std::bit_cast<float>(0x7FC00000u);
            volatile float nanNegIn = std::bit_cast<float>(0xFFC00000u);
            t.Equals(floatBits(FPU_ADD_S(nanPosIn, 1.0f)), 0x7F7FFFFFu,
                     "FPU_ADD_S(+NaN, 1) is +FLT_MAX");
            t.Equals(floatBits(FPU_ADD_S(nanNegIn, 1.0f)), 0xFF7FFFFFu,
                     "FPU_ADD_S(-NaN, 1) is -FLT_MAX");
            t.Equals(floatBits(FPU_SUB_S(nanNegIn, nanNegIn)), 0x00000000u,
                     "FPU_SUB_S(-NaN, -NaN) is +0");
        });

        tc.Run("FPU_add_sub_mul_normal_pairs_bit_identical", [](TestCase &t)
        {
            // Exponents 64..189 neither overflow nor denormalize, so FPU_ADD_S/FPU_SUB_S/FPU_MUL_S must match IEEE + - *
            // bit for bit. The operands are read through volatile so each operation runs at run time, not folded.
            std::mt19937 rng(20261229u);
            const auto normalFloat = [&rng]() -> float
            {
                const uint32_t sign = (static_cast<uint32_t>(rng()) & 1u) << 31;
                const uint32_t exponent = (64u + static_cast<uint32_t>(rng()) % 126u) << 23;
                return std::bit_cast<float>(sign | exponent | (static_cast<uint32_t>(rng()) & 0x7FFFFFu));
            };
            unsigned mismatches = 0;
            for (unsigned i = 0; i < 10000; ++i)
            {
                volatile float va = normalFloat();
                volatile float vb = normalFloat();
                const float a = va;
                const float b = vb;
                if (std::bit_cast<uint32_t>(FPU_ADD_S(va, vb)) != std::bit_cast<uint32_t>(a + b)) ++mismatches;
                if (std::bit_cast<uint32_t>(FPU_SUB_S(va, vb)) != std::bit_cast<uint32_t>(a - b)) ++mismatches;
                if (std::bit_cast<uint32_t>(FPU_MUL_S(va, vb)) != std::bit_cast<uint32_t>(a * b)) ++mismatches;
            }
            t.Equals(mismatches, 0u, "FPU_ADD_S/FPU_SUB_S/FPU_MUL_S match IEEE + - * bit for bit on 10000 normal-range pairs");
        });

        tc.Run("COP1_R5900_cvt_w_s_truncation", [](TestCase &t)
        {
            auto fromBits = [](uint32_t bits)
            {
                float f = 0.0f;
                std::memcpy(&f, &bits, sizeof(f));
                return f;
            };

            // Positive truncation across half-integers
            t.Equals(FPU_CVT_W_S(0.0f), int32_t{0}, "FPU_CVT_W_S(0.0f)");
            t.Equals(FPU_CVT_W_S(0.499f), int32_t{0}, "FPU_CVT_W_S(0.499f)");
            t.Equals(FPU_CVT_W_S(0.5f), int32_t{0}, "FPU_CVT_W_S(0.5f) truncates");
            t.Equals(FPU_CVT_W_S(0.5833333f), int32_t{0}, "FPU_CVT_W_S(0.5833333f) truncates");
            t.Equals(FPU_CVT_W_S(0.999f), int32_t{0}, "FPU_CVT_W_S(0.999f) truncates");
            t.Equals(FPU_CVT_W_S(1.0f), int32_t{1}, "FPU_CVT_W_S(1.0f)");
            t.Equals(FPU_CVT_W_S(1.5f), int32_t{1}, "FPU_CVT_W_S(1.5f) truncates");
            t.Equals(FPU_CVT_W_S(1.999f), int32_t{1}, "FPU_CVT_W_S(1.999f) truncates");
            t.Equals(FPU_CVT_W_S(2.5f), int32_t{2}, "FPU_CVT_W_S(2.5f) truncates");

            // Negative truncation toward zero
            t.Equals(FPU_CVT_W_S(-0.0f), int32_t{0}, "FPU_CVT_W_S(-0.0f)");
            t.Equals(FPU_CVT_W_S(-0.5f), int32_t{0}, "FPU_CVT_W_S(-0.5f) truncates toward zero");
            t.Equals(FPU_CVT_W_S(-0.5833333f), int32_t{0}, "FPU_CVT_W_S(-0.5833333f) truncates toward zero");
            t.Equals(FPU_CVT_W_S(-0.999f), int32_t{0}, "FPU_CVT_W_S(-0.999f) truncates toward zero");
            t.Equals(FPU_CVT_W_S(-1.0f), int32_t{-1}, "FPU_CVT_W_S(-1.0f)");
            t.Equals(FPU_CVT_W_S(-1.5f), int32_t{-1}, "FPU_CVT_W_S(-1.5f) truncates toward zero");
            t.Equals(FPU_CVT_W_S(-1.999f), int32_t{-1}, "FPU_CVT_W_S(-1.999f) truncates toward zero");
            t.Equals(FPU_CVT_W_S(-2.5f), int32_t{-2}, "FPU_CVT_W_S(-2.5f) truncates toward zero");

            // Exact int32 boundaries and overflow saturation
            t.Equals(FPU_CVT_W_S(2147483520.0f), int32_t{2147483520}, "FPU_CVT_W_S max exact float");
            t.Equals(FPU_CVT_W_S(-2147483520.0f), int32_t{-2147483520}, "FPU_CVT_W_S min exact neg float");
            t.Equals(FPU_CVT_W_S(2147483648.0f), INT32_MAX, "FPU_CVT_W_S(2^31) saturates to INT32_MAX");
            t.Equals(FPU_CVT_W_S(-2147483648.0f), INT32_MIN, "FPU_CVT_W_S(-2^31) saturates to INT32_MIN");
            t.Equals(FPU_CVT_W_S(3.4e38f), INT32_MAX, "FPU_CVT_W_S(+3.4e38) saturates to INT32_MAX");
            t.Equals(FPU_CVT_W_S(-3.4e38f), INT32_MIN, "FPU_CVT_W_S(-3.4e38) saturates to INT32_MIN");
            t.Equals(FPU_CVT_W_S(std::numeric_limits<float>::infinity()), INT32_MAX, "FPU_CVT_W_S(+Inf)");
            t.Equals(FPU_CVT_W_S(-std::numeric_limits<float>::infinity()), INT32_MIN, "FPU_CVT_W_S(-Inf)");
            t.Equals(FPU_CVT_W_S(fromBits(0x7FC00000u)), INT32_MAX, "FPU_CVT_W_S(+NaN)");
            t.Equals(FPU_CVT_W_S(fromBits(0xFFC00000u)), INT32_MIN, "FPU_CVT_W_S(-NaN)");
            t.Equals(FPU_TRUNC_W_S(0.75f), int32_t{0}, "FPU_TRUNC_W_S(0.75f)");
            t.Equals(FPU_TRUNC_W_S(-0.75f), int32_t{0}, "FPU_TRUNC_W_S(-0.75f)");

            // Regression check mimicking FUN_00157a00 fractional-frame progression
            for (int32_t k = 0; k < 24; ++k)
            {
                const float time = static_cast<float>(k) / 12.0f;
                const int32_t idx = FPU_CVT_W_S(time);
                const float frac = time - static_cast<float>(idx);
                t.Equals(idx, k / 12, "Fractional frame index truncates toward zero");
                t.IsTrue(frac >= 0.0f && frac < 1.0f, "Fractional frame offset stays in [0, 1)");
            }
        });

        tc.Run("CVT_S_W_rounds_toward_zero", [](TestCase &t)
        {
            // volatile, so that the processor converts and not the compiler.
            auto check = [&t](int32_t from, float to)
            {
                volatile int32_t value = from;
                t.Equals(FPU_CVT_S_W(value), to, "CVT.S.W should cut off what a float has no room for");
            };
            check(0, 0.0f);
            check(1, 1.0f);
            check(-1, -1.0f);
            check(16777216, 16777216.0f);
            check(16777217, 16777216.0f);
            check(16777219, 16777218.0f);
            check(-16777219, -16777218.0f);
            check(INT32_MAX, 2147483520.0f);
            check(INT32_MIN, -2147483648.0f);
        });

        // The way games turn rand() into one of n: the last one must be n - 1.
        tc.Run("Largest_random_number_stays_in_range", [](TestCase &t)
        {
            volatile int32_t largest = INT32_MAX;
            const float unit = FPU_DIV_S(FPU_CVT_S_W(largest), 2147483648.0f);
            t.IsTrue(unit < 1.0f, "rand() / 2^31 should stay below 1");
            int wrong = 0;
            for (int32_t n = 1; n <= 1000; ++n)
                wrong += FPU_CVT_W_S(FPU_MUL_S(unit, FPU_CVT_S_W(n))) != n - 1;
            t.Equals(wrong, 0, "the largest number should pick the last of n entries, for every n up to 1000");
        });

        tc.Run("ClipAll_overflowing_x_saturates_and_culls", [](TestCase &t)
        {
            // Vertex (Inf, 0, 0, 1) with an identity matrix. Raw math gives tw = 0*Inf = NaN, so every comparison is
            // false and the vertex looks inside. Saturated, x = FLT_MAX is above hi = 1, so the vertex is outside.
            const float inf = std::numeric_limits<float>::infinity();
            VuEnv env;
            float ident[16]{};
            makeIdentity(ident);
            writeVec4(env, kA, -1.0f, -1.0f, 0.0f, 0.0f); // lo
            writeVec4(env, kB, 1.0f, 1.0f, 0.0f, 0.0f);   // hi
            writeMat4(env, kC, ident);
            writeVec4(env, kArr, inf, 0.0f, 0.0f, 1.0f);
            SET_GPR_U32(&env.ctx, 4, kA);
            SET_GPR_U32(&env.ctx, 5, kB);
            SET_GPR_U32(&env.ctx, 6, kC);
            SET_GPR_U32(&env.ctx, 7, kArr);
            SET_GPR_U32(&env.ctx, 8, 1u);
            ps2_stubs::sceVu0ClipAll(env.rdram.data(), &env.ctx, &env.runtime);
            t.Equals(static_cast<int32_t>(getRegU32(&env.ctx, 2)), 1,
                     "ClipAll with an Inf x should saturate the vertex to outside and return 1 (cull)");
        });

        tc.Run("ClipAll_boundary_is_exact_on_normal_values", [](TestCase &t)
        {
            // tx = 0.1f * 3 is the same float in the test and in the stub. A hi equal to tx leaves the vertex on the
            // boundary, which counts as inside (the comparisons are strict). One ulp below tx the vertex is outside.
            const float tx = 0.1f * 3.0f;
            const auto runClip = [](float hiX)
            {
                VuEnv env;
                float m[16]{};
                makeIdentity(m);
                m[0] = 0.1f;
                writeVec4(env, kA, -1.0f, -1.0f, 0.0f, 0.0f); // lo
                writeVec4(env, kB, hiX, 1.0f, 0.0f, 0.0f);    // hi
                writeMat4(env, kC, m);
                writeVec4(env, kArr, 3.0f, 0.0f, 0.0f, 1.0f);
                SET_GPR_U32(&env.ctx, 4, kA);
                SET_GPR_U32(&env.ctx, 5, kB);
                SET_GPR_U32(&env.ctx, 6, kC);
                SET_GPR_U32(&env.ctx, 7, kArr);
                SET_GPR_U32(&env.ctx, 8, 1u);
                ps2_stubs::sceVu0ClipAll(env.rdram.data(), &env.ctx, &env.runtime);
                return static_cast<int32_t>(getRegU32(&env.ctx, 2));
            };
            t.Equals(runClip(tx), 0, "ClipAll should keep a vertex exactly on the hi boundary (return 0)");
            t.Equals(runClip(std::nextafter(tx, 0.0f)), 1,
                     "ClipAll should cull a vertex one ulp past the hi boundary (return 1)");
        });

        tc.Run("CameraMatrix_overflowing_fwd_gives_finite_matrix", [](TestCase &t)
        {
            // fwd = (Inf, 0, 0, 0) with up = +Y. Raw math gives 0*Inf = NaN in the cross product and Inf in the
            // normalize. Saturated, every lane of the view matrix is finite.
            const float inf = std::numeric_limits<float>::infinity();
            VuEnv env;
            writeVec4(env, kA, 1.0f, 2.0f, 3.0f, 0.0f); // eye
            writeVec4(env, kB, inf, 0.0f, 0.0f, 0.0f);  // fwd
            writeVec4(env, kC, 0.0f, 1.0f, 0.0f, 0.0f); // up
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kB);
            SET_GPR_U32(&env.ctx, 7, kC);
            ps2_stubs::sceVu0CameraMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float out[16]{};
            readMat4(env, kDst, out);
            bool finite = true;
            for (unsigned i = 0; i < 16; ++i)
            {
                finite = finite && !hasInfOrNaNBits(out[i]);
            }
            t.IsTrue(finite, "CameraMatrix with an Inf forward vector should not produce Inf or NaN lanes");
        });

        tc.Run("CameraMatrix_normal_exact_bits", [](TestCase &t)
        {
            // Eye (1, 2, 3) with the standard basis: the rotation is the identity and the translation row is -eye.
            // Every lane is exact (the zero lanes are +0), so the result is compared bit for bit.
            VuEnv env;
            writeVec4(env, kA, 1.0f, 2.0f, 3.0f, 0.0f); // eye
            writeVec4(env, kB, 0.0f, 0.0f, 1.0f, 0.0f); // fwd
            writeVec4(env, kC, 0.0f, 1.0f, 0.0f, 0.0f); // up
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kB);
            SET_GPR_U32(&env.ctx, 7, kC);
            ps2_stubs::sceVu0CameraMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float out[16]{};
            readMat4(env, kDst, out);
            const float want[16] = {
                1.0f, 0.0f, 0.0f, 0.0f,
                0.0f, 1.0f, 0.0f, 0.0f,
                0.0f, 0.0f, 1.0f, 0.0f,
                -1.0f, -2.0f, -3.0f, 1.0f,
            };
            bool same = true;
            for (unsigned i = 0; i < 16; ++i)
            {
                same = same && floatBits(out[i]) == floatBits(want[i]);
            }
            t.IsTrue(same, "CameraMatrix on the standard basis should give the identity with translation -eye, bit for bit");
        });

        tc.Run("NormalLightMatrix_overflowing_lights_give_finite_matrix", [](TestCase &t)
        {
            // l0 = (Inf, 0, 0, 0) and l1 = (0, NaN, 0, 0). Raw math gives Inf and NaN lanes. Saturated, every lane is finite.
            const float inf = std::numeric_limits<float>::infinity();
            const float nanPos = std::bit_cast<float>(0x7FC00001u);
            VuEnv env;
            writeVec4(env, kA, inf, 0.0f, 0.0f, 0.0f);
            writeVec4(env, kB, 0.0f, nanPos, 0.0f, 0.0f);
            writeVec4(env, kC, 0.0f, 0.0f, 1.0f, 0.0f);
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kB);
            SET_GPR_U32(&env.ctx, 7, kC);
            ps2_stubs::sceVu0NormalLightMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float out[16]{};
            readMat4(env, kDst, out);
            bool finite = true;
            for (unsigned i = 0; i < 16; ++i)
            {
                finite = finite && !hasInfOrNaNBits(out[i]);
            }
            t.IsTrue(finite, "NormalLightMatrix with Inf and NaN lights should not produce Inf or NaN lanes");
        });

        tc.Run("NormalLightMatrix_normal_exact_bits", [](TestCase &t)
        {
            // Lights (1, 2, 2), (2, 3, 6) and (4, 4, 2) have lengths 3, 7 and 6, so each row is -light * (1/len).
            // The output is the transpose of those rows, with w = 0 in the last column of each row and [15] = 1.
            VuEnv env;
            writeVec4(env, kA, 1.0f, 2.0f, 2.0f, 0.0f);
            writeVec4(env, kB, 2.0f, 3.0f, 6.0f, 0.0f);
            writeVec4(env, kC, 4.0f, 4.0f, 2.0f, 0.0f);
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 5, kA);
            SET_GPR_U32(&env.ctx, 6, kB);
            SET_GPR_U32(&env.ctx, 7, kC);
            ps2_stubs::sceVu0NormalLightMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float out[16]{};
            readMat4(env, kDst, out);
            // The inverses are read through volatile so the products below are computed at run time, as in the stub.
            // Folding -3 * (1/7) into one quotient would round differently: -3/7 rounds to ...B7, -3 * fl(1/7) to ...B8.
            volatile float inv0Store = 1.0f / 3.0f;
            volatile float inv1Store = 1.0f / 7.0f;
            volatile float inv2Store = 1.0f / 6.0f;
            const float i0 = inv0Store;
            const float i1 = inv1Store;
            const float i2 = inv2Store;
            const float want[16] = {
                -1.0f * i0, -2.0f * i1, -4.0f * i2, 0.0f,
                -2.0f * i0, -3.0f * i1, -4.0f * i2, 0.0f,
                -2.0f * i0, -6.0f * i1, -2.0f * i2, 0.0f,
                0.0f, 0.0f, 0.0f, 1.0f,
            };
            bool same = true;
            for (unsigned i = 0; i < 16; ++i)
            {
                same = same && floatBits(out[i]) == floatBits(want[i]);
            }
            t.IsTrue(same, "NormalLightMatrix on exact lengths should match the transposed -light/len rows bit for bit");
        });

        tc.Run("ViewScreenMatrix_overflowing_far_gives_finite_matrix", [](TestCase &t)
        {
            // p8 = Inf with p7 = 1: raw math gives denom = Inf and zScale = Inf/Inf = NaN. Saturated, denom = FLT_MAX
            // and both z terms come out as 1 (the limit of the formula as p8 grows), so every lane is finite.
            VuEnv env;
            env.ctx.f[12] = 1.0f; // p0
            env.ctx.f[13] = 1.0f; // p1
            env.ctx.f[14] = 1.0f; // p2
            env.ctx.f[15] = 0.0f; // p3
            env.ctx.f[16] = 0.0f; // p4
            env.ctx.f[17] = 1.0f; // p5
            env.ctx.f[18] = 2.0f; // p6
            env.ctx.f[19] = 1.0f; // p7
            const float p8 = std::numeric_limits<float>::infinity();
            std::memcpy(getMemPtr(env.rdram.data(), kSp), &p8, sizeof(p8));
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 29, kSp);
            ps2_stubs::sceVu0ViewScreenMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float out[16]{};
            readMat4(env, kDst, out);
            bool finite = true;
            for (unsigned i = 0; i < 16; ++i)
            {
                finite = finite && !hasInfOrNaNBits(out[i]);
            }
            t.IsTrue(finite, "ViewScreenMatrix with an Inf far plane should not produce Inf or NaN lanes");
            t.IsTrue(floatBits(out[10]) == floatBits(1.0f), "ViewScreenMatrix with an Inf far plane should give out[10] (zOffset) == 1.0f");
            t.IsTrue(floatBits(out[14]) == floatBits(1.0f), "ViewScreenMatrix with an Inf far plane should give out[14] (zScale) == 1.0f");
        });

        tc.Run("ViewScreenMatrix_normal_exact_bits", [](TestCase &t)
        {
            // p5 = 1, p6 = 2, p7 = 100, p8 = 300: zScale = 300*100*1 / 200 = 150 and zOffset = (300 - 200) / 200 = 0.5.
            // Both are exact, so the matrix entries that carry them (out[14] and out[10]) are compared bit for bit.
            VuEnv env;
            env.ctx.f[12] = 1.0f;   // p0
            env.ctx.f[13] = 1.0f;   // p1
            env.ctx.f[14] = 1.0f;   // p2
            env.ctx.f[15] = 0.0f;   // p3
            env.ctx.f[16] = 0.0f;   // p4
            env.ctx.f[17] = 1.0f;   // p5
            env.ctx.f[18] = 2.0f;   // p6
            env.ctx.f[19] = 100.0f; // p7
            const float p8 = 300.0f;
            std::memcpy(getMemPtr(env.rdram.data(), kSp), &p8, sizeof(p8));
            SET_GPR_U32(&env.ctx, 4, kDst);
            SET_GPR_U32(&env.ctx, 29, kSp);
            ps2_stubs::sceVu0ViewScreenMatrix(env.rdram.data(), &env.ctx, &env.runtime);
            float out[16]{};
            readMat4(env, kDst, out);
            t.IsTrue(floatBits(out[14]) == floatBits(150.0f) && floatBits(out[10]) == floatBits(0.5f),
                     "ViewScreenMatrix zScale and zOffset should match the exact formula bit for bit");
        });
    });
}
