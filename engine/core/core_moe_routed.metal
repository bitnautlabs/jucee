// SPDX-License-Identifier: Apache-2.0 AND MIT
// Copyright 2025 oMLX contributors, licensed under the Apache License 2.0 (engine/licenses/Apache-2.0.txt).
// Copyright Apple Inc. (MLX), MIT-licensed: MLX's headers below keep Apple's copyright lines, and its licence
// text is in THIRD_PARTY_NOTICES.md.
// The routed experts' down projection on the tensor units, ported from oMLX 0.7.1.dev2's
// omlx/patches/m5_gather_qmm_nax.py (https://github.com/jundot/omlx: sorted_gather_qmm's tile pre-pass, gather_seg,
// TileLoader, Geo) as MLX generated it, with MLX's headers inlined as it compiled them
// (https://github.com/ml-explore/mlx: steel/gemm/nax.h, utils.h, bf16.h, fp4.h, fp8.h).
// Changed by the Jucee authors: the GGUF Q4_K and MXFP4 quantizations and their tile loaders (Q4KQ, MxQ,
// TileLoader<Q4KQ, ...>), routed_seg (gather_seg with each row's float partial stored at its token and slot),
// tile_of and the tile list built from the routed counts, and the entry kernels at the end.
typedef half float16_t;
typedef bfloat bfloat16_t;
// Copyright © 2025 Apple Inc.


#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>

// Copyright © 2024 Apple Inc.


#define STEEL_CONST static constant constexpr const
#define STEEL_PRAGMA_UNROLL _Pragma("clang loop unroll(full)")
#define STEEL_PRAGMA_NO_UNROLL _Pragma("clang loop unroll(disable)")
// Copyright © 2024 Apple Inc.


#include <metal_stdlib>
// Copyright © 2024 Apple Inc.


#include <metal_stdlib>

#pragma METAL internals : enable

namespace metal {

template <typename T>
struct is_empty : metal::bool_constant<__is_empty(T)> {};

#ifdef __cpp_variable_templates
template <typename T>
constexpr constant bool is_empty_v = is_empty<T>::value;
#endif

template <typename... Ts>
struct make_void {
  typedef void type;
};

template <typename... Ts>
using void_t = typename make_void<Ts...>::type;

template <class T>
struct is_static : metal::bool_constant<is_empty<remove_cv_t<T>>::value> {};

template <typename T>
struct pointer_element {};

template <typename T>
struct pointer_element<thread T*> {
  using type = remove_cv_t<T>;
};
template <typename T>
struct pointer_element<device T*> {
  using type = remove_cv_t<T>;
};
template <typename T>
struct pointer_element<constant T*> {
  using type = remove_cv_t<T>;
};
template <typename T>
struct pointer_element<threadgroup T*> {
  using type = remove_cv_t<T>;
};

template <typename T>
using pointer_element_t = typename pointer_element<remove_cv_t<T>>::type;

}

#pragma METAL internals : disable

#pragma METAL internals : enable

namespace mlx {
namespace steel {

template <typename T, T v>
struct integral_constant {
  static constexpr constant T value = v;
  using value_type = T;
  using type = integral_constant;

  METAL_FUNC constexpr operator value_type() const thread noexcept {
    return value;
  }
};

template <bool B>
using bool_constant = integral_constant<bool, B>;
using true_type = bool_constant<true>;
using false_type = bool_constant<false>;

template <class T>
struct is_integral : bool_constant<metal::is_integral<T>::value> {};

template <class T, T v>
struct is_integral<integral_constant<T, v>>
    : bool_constant<metal::is_integral<T>::value> {};

template <typename T>
constexpr constant bool is_integral_v = is_integral<T>::value;

template <int val>
using Int = integral_constant<int, val>;

#define integral_const_binop(__op__, __operator__)          \
  template <typename T, T tv, typename U, U uv>             \
  METAL_FUNC constexpr auto __operator__(                   \
      integral_constant<T, tv>, integral_constant<U, uv>) { \
    constexpr auto res = tv __op__ uv;                      \
    using res_t = metal::remove_addrspace_t<decltype(res)>; \
    return integral_constant<res_t, res>{};                 \
  }

integral_const_binop(+, operator+);
integral_const_binop(-, operator-);
integral_const_binop(*, operator*);
integral_const_binop(/, operator/);

integral_const_binop(==, operator==);
integral_const_binop(!=, operator!=);
integral_const_binop(<, operator<);
integral_const_binop(>, operator>);
integral_const_binop(<=, operator<=);
integral_const_binop(>=, operator>=);

integral_const_binop(&&, operator&&);
integral_const_binop(||, operator||);

template <typename T, typename = metal::enable_if_t<!is_integral_v<T>>>
METAL_FUNC constexpr auto operator||(true_type, T) {
  return true_type{};
}
template <typename T, typename = metal::enable_if_t<!is_integral_v<T>>>
METAL_FUNC constexpr auto operator||(T, true_type) {
  return true_type{};
}

template <typename T, typename = metal::enable_if_t<!is_integral_v<T>>>
METAL_FUNC constexpr auto operator&&(false_type, T) {
  return false_type{};
}

template <typename T, typename = metal::enable_if_t<!is_integral_v<T>>>
METAL_FUNC constexpr auto operator&&(T, false_type) {
  return false_type{};
}

template <typename F>
void dispatch_bool(bool v, F f) {
  if (v) {
    f(true_type{});
  } else {
    f(false_type{});
  }
}

template <int start, int stop, int step, typename F>
constexpr void const_for_loop(F f) {
  if constexpr (start < stop) {
    constexpr auto idx = Int<start>{};
    f(idx);
    const_for_loop<start + step, stop, step, F>(f);
  }
}

#undef integral_const_binop

template <typename T>
METAL_FUNC constexpr T sum(T x) {
  return x;
}

template <typename T, typename... Us>
METAL_FUNC constexpr auto sum(T x, Us... us) {
  return x + sum(us...);
}

}
}

#pragma METAL internals : disable

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

namespace mlx {
namespace steel {

struct BaseNAXFrag {
  STEEL_CONST short kFragRows = 16;
  STEEL_CONST short kFragCols = 16;

  STEEL_CONST short kElemsPerFrag = (kFragRows * kFragCols) / 32;

  STEEL_CONST short kElemRows = 2;
  STEEL_CONST short kElemCols = 4;

  STEEL_CONST short kElemRowsJump = 8;

  static_assert(
      kElemRows * kElemCols == kElemsPerFrag,
      "MMAFrag shape is not consistent with MMAFrag size");

  template <typename U>
  using dtype_frag_t = typename metal::vec<U, kElemsPerFrag>;

  METAL_FUNC static short2 get_coord() {
    const ushort simd_lane_id = __metal_get_thread_index_in_simdgroup(ushort());
    const short qid = simd_lane_id >> 2;
    const short fm = ((qid & 4) | ((simd_lane_id >> 1) & 3));
    const short fn = ((qid & 2) | (simd_lane_id & 1)) * 4;
    return short2{fn, fm};
  }

  METAL_FUNC static short2 get_coord(short idx) {
    const ushort simd_lane_id = __metal_get_thread_index_in_simdgroup(ushort());
    const short qid = simd_lane_id >> 2;
    const short fm = ((qid & 4) | ((simd_lane_id >> 1) & 3)) + (idx >> 2) * 8;
    const short fn = ((qid & 2) | (simd_lane_id & 1)) * 4 + idx % 4;
    return short2{fn, fm};
  }

  template <
      typename T,
      typename SrcPtrType,
      typename StrX,
      typename StrY,
      typename OffX = Int<0>,
      typename OffY = Int<0>>
  METAL_FUNC static constexpr void load(
      thread dtype_frag_t<T>& dst,
      SrcPtrType src,
      StrX str_x,
      StrY str_y,
      OffX off_x = {},
      OffY off_y = {}) {
    const short2 sc = get_coord();
    src += sc.y * str_x + sc.x * str_y;

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      const auto r = off_x + i * kElemRowsJump;
      const auto c = off_y;

      if constexpr (metal::is_same_v<StrY, Int<1>>) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < kElemCols; j++) {
          dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + c + j]);
        }
      } else {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < kElemCols; j++) {
          dst[i * kElemCols + j] =
              static_cast<T>(src[r * str_x + (c + j) * str_y]);
        }
      }
    }
  }

  template <
      typename T,
      typename SrcPtrType,
      typename StrX,
      typename StrY,
      typename LimX,
      typename OffX = Int<0>,
      typename OffY = Int<0>>
  METAL_FUNC static constexpr void load_rows(
      thread dtype_frag_t<T>& dst,
      SrcPtrType src,
      StrX str_x,
      StrY str_y,
      LimX lim_x,
      OffX off_x = {},
      OffY off_y = {}) {
    const short2 sc = get_coord();
    src += sc.y * str_x + sc.x * str_y;
    auto lx = lim_x - sc.y;

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      const auto r = off_x + i * kElemRowsJump;
      const auto c = off_y;

      if (r < lx) {
        if constexpr (metal::is_same_v<StrY, Int<1>>) {
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < kElemCols; j++) {
            dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + (c + j)]);
          }
        } else {
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < kElemCols; j++) {
            dst[i * kElemCols + j] =
                static_cast<T>(src[r * str_x + (c + j) * str_y]);
          }
        }

      } else {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < kElemCols; j++) {
          dst[i * kElemCols + j] = T(0);
        }
      }
    }
  }

  template <
      typename T,
      typename SrcPtrType,
      typename StrX,
      typename StrY,
      typename LimX,
      typename LimY,
      typename OffX = Int<0>,
      typename OffY = Int<0>>
  METAL_FUNC static constexpr void load_safe(
      thread dtype_frag_t<T>& dst,
      SrcPtrType src,
      StrX str_x,
      StrY str_y,
      LimX lim_x,
      LimY lim_y,
      OffX off_x = {},
      OffY off_y = {}) {
    const short2 sc = get_coord();
    src += sc.y * str_x + sc.x * str_y;
    auto lx = lim_x - sc.y;
    auto ly = lim_y - sc.x;

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      const auto r = off_x + i * kElemRowsJump;
      const auto c = off_y;
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        if ((r < lx) && ((c + j) < ly)) {
          dst[i * kElemCols + j] =
              static_cast<T>(src[r * str_x + (c + j) * str_y]);
        } else {
          dst[i * kElemCols + j] = T(0);
        }
      }
    }
  }

  template <
      typename T,
      typename DstPtrType,
      typename StrX,
      typename StrY,
      typename OffX = Int<0>,
      typename OffY = Int<0>>
  METAL_FUNC static constexpr void store(
      const thread dtype_frag_t<T>& src,
      DstPtrType dst,
      StrX str_x,
      StrY str_y,
      OffX off_x = {},
      OffY off_y = {}) {
    using U = pointer_element_t<DstPtrType>;

    const short2 sc = get_coord();
    dst += sc.y * str_x + sc.x * str_y;

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      const auto r = off_x + i * kElemRowsJump;
      const auto c = off_y;

      if constexpr (metal::is_same_v<StrY, Int<1>>) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < kElemCols; j++) {
          dst[r * str_x + c + j] = static_cast<U>(src[i * kElemCols + j]);
        }
      } else {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < kElemCols; j++) {
          dst[r * str_x + (c + j) * str_y] =
              static_cast<U>(src[i * kElemCols + j]);
        }
      }
    }
  }

  template <
      typename T,
      typename DstPtrType,
      typename StrX,
      typename StrY,
      typename LimX,
      typename OffX = Int<0>,
      typename OffY = Int<0>>
  METAL_FUNC static constexpr void store_rows(
      const thread dtype_frag_t<T>& src,
      DstPtrType dst,
      StrX str_x,
      StrY str_y,
      LimX lim_x,
      OffX off_x = {},
      OffY off_y = {}) {
    using U = pointer_element_t<DstPtrType>;

    const short2 sc = get_coord();
    dst += sc.y * str_x + sc.x * str_y;
    auto lx = lim_x - sc.y;

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      const auto r = off_x + i * kElemRowsJump;
      const auto c = off_y;

      if (r < lx) {
        if constexpr (metal::is_same_v<StrY, Int<1>>) {
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < kElemCols; j++) {
            dst[r * str_x + c + j] = static_cast<U>(src[i * kElemCols + j]);
          }
        } else {
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < kElemCols; j++) {
            dst[r * str_x + (c + j) * str_y] =
                static_cast<U>(src[i * kElemCols + j]);
          }
        }
      }
    }
  }

  template <
      typename T,
      typename DstPtrType,
      typename StrX,
      typename StrY,
      typename LimX,
      typename LimY,
      typename OffX = Int<0>,
      typename OffY = Int<0>>
  METAL_FUNC static constexpr void store_safe(
      const thread dtype_frag_t<T>& src,
      DstPtrType dst,
      StrX str_x,
      StrY str_y,
      LimX lim_x,
      LimY lim_y,
      OffX off_x = {},
      OffY off_y = {}) {
    using U = pointer_element_t<DstPtrType>;

    const short2 sc = get_coord();
    dst += sc.y * str_x + sc.x * str_y;
    auto lx = lim_x - sc.y;
    auto ly = lim_y - sc.x;

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      const auto r = off_x + i * kElemRowsJump;
      const auto c = off_y;

      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        if (r < lx && (c + j) < ly) {
          dst[r * str_x + (c + j) * str_y] =
              static_cast<U>(src[i * kElemCols + j]);
        }
      }
    }
  }

  template <
      typename T,
      typename DstPtrType,
      typename StrX,
      typename StrY,
      typename StartX,
      typename StopX,
      typename StartY,
      typename StopY,
      typename OffX = Int<0>,
      typename OffY = Int<0>>
  METAL_FUNC static constexpr void store_slice(
      const thread dtype_frag_t<T>& src,
      DstPtrType dst,
      StrX str_x,
      StrY str_y,
      StartX start_x,
      StopX stop_x,
      StartY start_y,
      StopY stop_y,
      OffX off_x = Int<0>{},
      OffY off_y = Int<0>{}) {
    using U = pointer_element_t<DstPtrType>;

    const short2 sc = get_coord();

    const_for_loop<0, kElemRows, 1>([&](auto idx_row) {
      const auto r = off_x + idx_row * Int<kElemRowsJump>{};
      if (r >= stop_x - sc.y || r < start_x - sc.y) {
        return;
      }

      const_for_loop<0, kElemCols, 1>([&](auto idx_col) {
        const auto c = off_y + idx_col;
        if (c >= stop_y - sc.x || c < start_y - sc.x) {
          return;
        }

        const auto src_idx = idx_row * Int<kElemCols>{} + idx_col;
        dst[(r + sc.y) * str_x + (c + sc.x) * str_y] =
            static_cast<U>(src[src_idx]);
      });
    });
  }

  template <typename Op, typename T>
  METAL_FUNC static constexpr void row_reduce(
      thread const dtype_frag_t<T>& inp_vals,
      thread T* reduced_vals) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      T thr_reduce = Op::apply(
          Op::apply(inp_vals[i * kElemCols + 0], inp_vals[i * kElemCols + 1]),
          Op::apply(inp_vals[i * kElemCols + 2], inp_vals[i * kElemCols + 3]));

      T qgr_reduce = simd_shuffle_xor(thr_reduce, ushort(1));
      qgr_reduce = Op::apply(thr_reduce, qgr_reduce);

      T sgr_reduce = simd_shuffle_xor(qgr_reduce, ushort(8));
      sgr_reduce = Op::apply(qgr_reduce, sgr_reduce);

      reduced_vals[i] = Op::apply(reduced_vals[i], sgr_reduce);
    }
  }

  template <typename Op, typename T>
  METAL_FUNC static constexpr void row_bin_op(
      thread dtype_frag_t<T>& inp_vals,
      thread T* row_vals) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        inp_vals[i * kElemCols + j] =
            Op::apply(inp_vals[i * kElemCols + j], row_vals[i]);
      }
    }
  }

  template <
      typename CType,
      typename AType,
      typename BType,
      bool transpose_a = false,
      bool transpose_b = false>
  METAL_FUNC static constexpr void mma(
      thread dtype_frag_t<CType>& Cn0,
      thread dtype_frag_t<CType>& Cn1,
      const thread dtype_frag_t<AType>& A,
      metal::bool_constant<transpose_a>,
      const thread dtype_frag_t<BType>& Bn0,
      const thread dtype_frag_t<BType>& Bn1,
      metal::bool_constant<transpose_b>) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16,
        32,
        16,
        transpose_a,
        transpose_b,
        true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);

    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;

    auto ct_a =
        gemm_op
            .template get_left_input_cooperative_tensor<AType, BType, CType>();
    auto ct_b =
        gemm_op
            .template get_right_input_cooperative_tensor<AType, BType, CType>();

    auto ct_c = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>,
        CType>();

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      ct_a[i] = A[i];
    }

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      ct_b[i] = Bn0[i];
      ct_b[kElemsPerFrag + i] = Bn1[i];
    }

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      ct_c[i] = Cn0[i];
      ct_c[kElemsPerFrag + i] = Cn1[i];
    }

    gemm_op.run(ct_a, ct_b, ct_c);

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      Cn0[i] = ct_c[i];
      Cn1[i] = ct_c[kElemsPerFrag + i];
    }
  }

  template <
      typename CType,
      typename AType,
      typename BType,
      bool transpose_a = false,
      bool transpose_b = false>
  METAL_FUNC static constexpr void mma(
      thread dtype_frag_t<CType>& Cm0,
      thread dtype_frag_t<CType>& Cm1,
      const thread dtype_frag_t<AType>& Am0,
      const thread dtype_frag_t<AType>& Am1,
      metal::bool_constant<transpose_a>,
      const thread dtype_frag_t<BType>& B,
      metal::bool_constant<transpose_b>) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16,
        32,
        16,
        transpose_a,
        transpose_b,
        true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);

    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;

    auto ct_a =
        gemm_op
            .template get_left_input_cooperative_tensor<AType, BType, CType>();
    auto ct_b =
        gemm_op
            .template get_right_input_cooperative_tensor<AType, BType, CType>();

    auto ct_c = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>,
        CType>();

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      ct_a[i] = Am0[i];
      ct_a[kElemsPerFrag + i] = Am1[i];
    }

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      ct_b[i] = B[i];
    }

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      ct_c[i] = Cm0[i];
      ct_c[kElemsPerFrag + i] = Cm1[i];
    }

    gemm_op.run(ct_a, ct_b, ct_c);

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      Cm0[i] = ct_c[i];
      Cm1[i] = ct_c[kElemsPerFrag + i];
    }
  }
};

template <
    typename T,
    short kTileRows_,
    short kTileCols_,
    class NAXFrag_ = BaseNAXFrag>
struct NAXTile {
  using NAXFrag_t = NAXFrag_;
  using elem_type = T;

  STEEL_CONST short kFragRows = NAXFrag_t::kFragRows;
  STEEL_CONST short kFragCols = NAXFrag_t::kFragCols;
  STEEL_CONST short kElemsPerFrag = NAXFrag_t::kElemsPerFrag;

  STEEL_CONST short kTileRows = kTileRows_;
  STEEL_CONST short kTileCols = kTileCols_;

  STEEL_CONST short kRows = kTileRows * kFragRows;
  STEEL_CONST short kCols = kTileCols * kFragCols;

  STEEL_CONST short kNumFrags = kTileRows * kTileCols;
  STEEL_CONST short kElemsPerTile = kNumFrags * kElemsPerFrag;

  STEEL_CONST short kFragThrRows = NAXFrag_t::kElemRows;
  STEEL_CONST short kFragThrCols = NAXFrag_t::kElemCols;
  STEEL_CONST short kFragRowsJump = NAXFrag_t::kElemRowsJump;

  STEEL_CONST short kRowsPerThread = kTileRows * NAXFrag_t::kElemRows;
  STEEL_CONST short kColsPerThread = kTileCols * NAXFrag_t::kElemCols;

  typedef typename NAXFrag_t::template dtype_frag_t<T> frag_type;

  frag_type val_frags[kNumFrags];

  METAL_FUNC NAXTile() thread {}

  METAL_FUNC constexpr void clear() thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kNumFrags; ++i) {
      val_frags[i] = frag_type(0);
    }
  }

  METAL_FUNC constexpr thread frag_type& frag_at(const short i, const short j)
      thread {
    return val_frags[i * kTileCols + j];
  }

  METAL_FUNC constexpr const thread frag_type& frag_at(
      const short i,
      const short j) const thread {
    return val_frags[i * kTileCols + j];
  }

  template <int i, int j>
  METAL_FUNC constexpr thread frag_type& frag_at() thread {
    return val_frags[i * kTileCols + j];
  }

  template <int i, int j>
  METAL_FUNC constexpr const thread frag_type& frag_at() const thread {
    return val_frags[i * kTileCols + j];
  }

  template <bool transpose>
  METAL_FUNC constexpr thread frag_type& frag_at(
      const short i,
      const short j,
      metal::bool_constant<transpose>) thread {
    if constexpr (transpose) {
      return frag_at(j, i);
    } else {
      return frag_at(i, j);
    }
  }

  template <bool transpose>
  METAL_FUNC constexpr const thread frag_type& frag_at(
      const short i,
      const short j,
      metal::bool_constant<transpose>) const thread {
    if constexpr (transpose) {
      return frag_at(j, i);
    } else {
      return frag_at(i, j);
    }
  }

  template <int i, int j, bool transpose>
  METAL_FUNC constexpr thread frag_type& frag_at() thread {
    if constexpr (transpose) {
      return frag_at<j, i>();
    } else {
      return frag_at<i, j>();
    }
  }

  template <int i, int j, bool transpose>
  METAL_FUNC constexpr const thread frag_type& frag_at() const thread {
    if constexpr (transpose) {
      return frag_at<j, i>();
    } else {
      return frag_at<i, j>();
    }
  }

  METAL_FUNC thread elem_type* elems() thread {
    return reinterpret_cast<thread elem_type*>(val_frags);
  }

  METAL_FUNC const thread elem_type* elems() const thread {
    return reinterpret_cast<const thread elem_type*>(val_frags);
  }

  template <typename Op>
  METAL_FUNC void row_reduce(
      thread metal::vec<T, kRowsPerThread>& vals) const thread {
    auto vptr = (thread T*)(&vals);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        NAXFrag_t::template row_reduce<Op>(
            frag_at(i, j), &vptr[i * kFragThrRows]);
      }
    }
  }

  template <typename Op>
  METAL_FUNC void row_bin_op(
      thread metal::vec<T, kRowsPerThread>& vals) thread {
    auto vptr = (thread T*)(&vals);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        NAXFrag_t::template row_bin_op<Op>(
            frag_at(i, j), &vptr[i * kFragThrRows]);
      }
    }
  }

  template <typename U, int str_x, int str_y>
  METAL_FUNC void load(const threadgroup U* src) thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
        NAXFrag_t::load(
            frag_at<idx_row.value, idx_col.value>(),
            src,
            Int<str_x>{},
            Int<str_y>{},
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }

  template <typename U, int str_x, int str_y>
  METAL_FUNC void store(threadgroup U* dst) const thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
        NAXFrag_t::store(
            frag_at<idx_row.value, idx_col.value>(),
            dst,
            Int<str_x>{},
            Int<str_y>{},
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }

  template <typename U>
  METAL_FUNC void load(const device U* src, const int ld) thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
        NAXFrag_t::load(
            frag_at<idx_row.value, idx_col.value>(),
            src,
            ld,
            Int<1>{},
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }

  template <typename U>
  METAL_FUNC void store(device U* dst, const int ld) const thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
        NAXFrag_t::store(
            frag_at<idx_row.value, idx_col.value>(),
            dst,
            ld,
            Int<1>{},
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }

  template <typename U>
  METAL_FUNC void
  load_rows(const device U* src, const int ld, const short n_rows) thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
        NAXFrag_t::load_rows(
            frag_at<idx_row.value, idx_col.value>(),
            src,
            ld,
            Int<1>{},
            n_rows,
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }

  template <typename U>
  METAL_FUNC void load_safe(
      const device U* src,
      const int ld,
      const short2 src_tile_dims) thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
        NAXFrag_t::load_safe(
            frag_at<idx_row.value, idx_col.value>(),
            src,
            ld,
            Int<1>{},
            src_tile_dims.y,
            src_tile_dims.x,
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }

  template <typename U>
  METAL_FUNC void store_rows(device U* dst, const int ld, const short n_rows)
      const thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
        NAXFrag_t::store_rows(
            frag_at<idx_row.value, idx_col.value>(),
            dst,
            ld,
            Int<1>{},
            n_rows,
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }

  template <typename U>
  METAL_FUNC void store_safe(
      device U* dst,
      const int ld,
      const short2 dst_tile_dims) const thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
        NAXFrag_t::store_safe(
            frag_at<idx_row.value, idx_col.value>(),
            dst,
            ld,
            Int<1>{},
            dst_tile_dims.y,
            dst_tile_dims.x,
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }

  template <typename U>
  METAL_FUNC void store_slice(
      device U* dst,
      const int ld,
      const short2 start,
      const short2 stop) const thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) {
        NAXFrag_t::store_slice(
            frag_at<idx_row.value, idx_col.value>(),
            dst,
            ld,
            Int<1>{},
            start.y,
            stop.y,
            start.x,
            stop.x,
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }
};

template <
    class CTile,
    class ATile,
    class BTile,
    bool transpose_a,
    bool transpose_b>
METAL_FUNC void tile_matmad_nax(
    thread CTile& C,
    thread ATile& A,
    metal::bool_constant<transpose_a>,
    thread BTile& B,
    metal::bool_constant<transpose_b>) {
  constexpr short TMa = transpose_a ? ATile::kTileCols : ATile::kTileRows;
  constexpr short TM = CTile::kTileRows;
  static_assert(TMa == TM, "MXU tile matmul: M dimensions do not match");

  constexpr short TNb = transpose_b ? BTile::kTileRows : BTile::kTileCols;
  constexpr short TN = CTile::kTileCols;
  static_assert(TNb == TN, "MXU tile matmul: N dimensions do not match");

  constexpr short TKa = transpose_a ? ATile::kTileRows : ATile::kTileCols;
  constexpr short TK = transpose_b ? BTile::kTileCols : BTile::kTileRows;
  static_assert(TKa == TK, "MXU tile matmul: K dimensions do not match");

  constexpr auto ta = metal::bool_constant<transpose_a>{};
  constexpr auto tb = metal::bool_constant<transpose_b>{};

  if constexpr (TN == 1 && TM % 2 == 0) {
    STEEL_PRAGMA_UNROLL
    for (short mm = 0; mm < TM; mm += 2) {
      STEEL_PRAGMA_UNROLL
      for (short nn = 0; nn < TN; ++nn) {
        STEEL_PRAGMA_UNROLL
        for (short kk = 0; kk < TK; ++kk) {
          CTile::NAXFrag_t::mma(
              C.frag_at(mm, nn),
              C.frag_at(mm + 1, nn),
              A.frag_at(mm, kk, ta),
              A.frag_at(mm + 1, kk, ta),
              metal::bool_constant<transpose_a>{},
              B.frag_at(kk, nn, tb),
              metal::bool_constant<transpose_b>{});
        }
      }
    }
  } else if constexpr (TN % 2 == 0) {
    STEEL_PRAGMA_UNROLL
    for (short mm = 0; mm < TM; ++mm) {
      STEEL_PRAGMA_UNROLL
      for (short nn = 0; nn < TN; nn += 2) {
        STEEL_PRAGMA_UNROLL
        for (short kk = 0; kk < TK; ++kk) {
          CTile::NAXFrag_t::mma(
              C.frag_at(mm, nn),
              C.frag_at(mm, nn + 1),
              A.frag_at(mm, kk, ta),
              metal::bool_constant<transpose_a>{},
              B.frag_at(kk, nn, tb),
              B.frag_at(kk, nn + 1, tb),
              metal::bool_constant<transpose_b>{});
        }
      }
    }
  }
}

}
}

constant constexpr float F8E4M3_MAX = 448.0f;
constant constexpr float F4E2M1_MAX = 6.0f;

struct fp4_e2m1 {
  fp4_e2m1(float x) thread {
    if (metal::isnan(x)) {
      bits = 0x7;
      return;
    }

    const uint8_t sign_bit = (metal::signbit(x)) ? 0x8 : 0x0;
    x = metal::abs(x);

    if (x > 5.0f) {
      bits = 0x7;
    } else if (x >= 3.5f) {
      bits = 0x6;
    } else if (x > 2.5f) {
      bits = 0x5;
    } else if (x >= 1.75f) {
      bits = 0x4;
    } else if (x > 1.25f) {
      bits = 0x3;
    } else if (x >= 0.75f) {
      bits = 0x2;
    } else if (x > 0.25f) {
      bits = 0x1;
    } else {
      bits = 0x0;
    }
    bits |= sign_bit;
  }

  operator float16_t() thread {
    half converted = as_type<half>(ushort((bits & 7) << 9));
    converted *= 16384.0;
    return bits & 8 ? -converted : converted;
  }

  operator float() thread {
    return static_cast<float>(this->operator float16_t());
  }

  operator bfloat16_t() thread {
    return static_cast<bfloat16_t>(this->operator float16_t());
  }

  uint8_t bits;
};

struct fp8_e4m3 {
  template <typename T>
  fp8_e4m3(T f) thread {
    uint32_t fp8_max = 543 << 21;
    uint32_t denorm_mask = 141 << 23;
    uint32_t f_bits = as_type<uint32_t>(static_cast<float>(f));
    uint32_t sign = f_bits & 0x80000000;
    f_bits ^= sign;
    if (f_bits >= fp8_max) {
      bits = 0x7E;
    } else {
      if (f_bits < (121 << 23)) {
        f_bits = as_type<uint32_t>(
            as_type<float>(f_bits) + as_type<float>(denorm_mask));
        bits = static_cast<uint8_t>(f_bits - denorm_mask);
      } else {
        uint8_t mant_odd = (f_bits >> 20) & 1;
        f_bits += ((uint32_t)(7 - 127) << 23) + 0x7FFFF;
        f_bits += mant_odd;
        bits = static_cast<uint8_t>(f_bits >> 20);
      }
    }
    bits |= static_cast<uint8_t>(sign >> 24);
  }

  operator float16_t() thread {
    uint16_t v = (bits & 127) << 7;
    half converted = as_type<half>(v);
    converted *= 256.0;
    auto sign = bits & 128;
    return (sign ? -converted : converted);
  }

  operator bfloat16_t() thread {
    return static_cast<bfloat16_t>(this->operator float16_t());
  }

  operator float() thread {
    return static_cast<float>(this->operator float16_t());
  }

  uint8_t bits;
};

struct fp8_e8m0 {
  fp8_e8m0(float x) thread {
    if (!metal::isfinite(x)) {
      bits = 0xFF;
      return;
    }
    if (x < 0.0f) {
      bits = 0x00;
      return;
    }
    float le = metal::log2(x);
    int n = int(metal::round(le));

    n = n < -127 ? -127 : n;
    n = n > 127 ? 127 : n;
    bits = static_cast<uint8_t>(n + 127);
  }

  operator bfloat16_t() thread {
    uint16_t out = (bits == 0 ? 0x40 : (static_cast<uint16_t>(bits) << 7));
    return as_type<bfloat16_t>(out);
  }

  operator float() thread {
    uint32_t out = (bits == 0 ? 0x400000 : (static_cast<uint16_t>(bits) << 23));
    return as_type<float>(out);
  }

  uint8_t bits;
};

inline float mx_scale_round_up(float x) {
  fp8_e8m0 s(x);
  if (s.bits < 0xFE && float(s) < x) {
    s.bits += 1;
  }
  return float(s);
}
using namespace metal;
using namespace mlx::steel;

namespace omlx_gqmm {

STEEL_CONST int kBN = 64;
STEEL_CONST int kWN = 2;
STEEL_CONST short kSN = kBN / kWN;
STEEL_CONST short kSK = 32;
STEEL_CONST short kTN = kSN / 16;
STEEL_CONST short kTK = kSK / 16;

template <int BM, int BK>
struct Geo {
  STEEL_CONST int kBM = BM;
  STEEL_CONST int kBK = BK;
  STEEL_CONST short kSM = BM == 32 ? 16 : 32;
  STEEL_CONST short kTM = kSM / 16;
  STEEL_CONST int kWM = BM / kSM;
  STEEL_CONST int kThreads = kWM * kWN * 32;
  STEEL_CONST int kLT = (kThreads & (kThreads - 1)) == 0
      ? kThreads
      : (kThreads > 256 ? 256 : (kThreads > 128 ? 128 : 64));
  STEEL_CONST int kVPT = kBN * BK / kLT;
  STEEL_CONST int kTPR = BK / kVPT;
  static_assert(BM % kSM == 0 && BK % kSK == 0, "tile geometry");
  static_assert(kTPR >= 1 && kTPR * kVPT == BK, "loader split");
};

template <typename T, int GS, int BITS>
struct AffineQ {
  using WT = T;
  STEEL_CONST int kBits = BITS;
  STEEL_CONST int kGroup = GS;
  const device T* scales;
  const device T* biases;

  struct P {
    float s;
    float b;
  };

  METAL_FUNC static int row_bytes(int K) { return K * BITS / 8; }
  METAL_FUNC void advance(const size_t n) thread {
    scales += n;
    biases += n;
  }
  METAL_FUNC P params(const int g) const thread {
    return P{float(scales[g]), float(biases[g])};
  }
  METAL_FUNC static WT dq(thread const P& p, const uint32_t q) {
    return static_cast<WT>(p.s * float(q) + p.b);
  }
};

template <int GS>
struct Mxfp4Q {
  using WT = bfloat;
  STEEL_CONST int kBits = 4;
  STEEL_CONST int kGroup = GS;
  const device uint8_t* scales;

  struct P {
    float s;
  };

  METAL_FUNC static int row_bytes(int K) { return K * 4 / 8; }
  METAL_FUNC void advance(const size_t n) thread {
    scales += n;
  }
  METAL_FUNC P params(const int g) const thread {
    uint8_t sb = scales[g];
    return P{float(static_cast<bfloat>(*(thread fp8_e8m0*)(&sb)))};
  }
  METAL_FUNC static WT dq(thread const P& p, const uint32_t q) {
    uint8_t qb = uint8_t(q);
    return static_cast<WT>(p.s * float(*(thread fp4_e2m1*)(&qb)));
  }
};

METAL_FUNC int pair_row(const int r, const int half_n) {
  return ((r >> 4) & 1) * half_n + ((r >> 5) << 4) + (r & 15);
}

template <typename T, int EPI, typename DTile>
METAL_FUNC void store_act(
    thread const DTile& D,
    device T* y,
    const int ld,
    const int rows,
    const T limit);

template <typename Q, typename G, bool PAIR = false>
struct TileLoader {
  using WT = typename Q::WT;
  using P = typename Q::P;
  STEEL_CONST int kBits = Q::kBits;
  STEEL_CONST int kVPT = G::kVPT;
  STEEL_CONST int kWords = kVPT * kBits / 32;
  STEEL_CONST int kPer = 32 / kBits;
  STEEL_CONST uint32_t kMask = (1u << kBits) - 1u;
  STEEL_CONST int kGV = kVPT < Q::kGroup ? kVPT : Q::kGroup;
  STEEL_CONST int kNG = kVPT / kGV;
  STEEL_CONST int kWPG = kGV * kBits / 32;
  STEEL_CONST int kBKP = G::kBK + 16 / sizeof(WT);
  static_assert(kWords * 32 == kVPT * kBits, "whole words per thread");
  static_assert(kWPG >= 1 && kNG * kWPG == kWords, "group split");

  const device uint32_t* src;
  Q q;
  const short row;
  const short col;
  uint32_t raw[kWords];
  P p[kNG];

  METAL_FUNC TileLoader(
      const device uint8_t* w_tile,
      const int K,
      thread const Q& q_,
      const uint lid,
      const int half_n = 0) thread
      : q(q_),
        row(short(lid / G::kTPR)),
        col(short((lid % G::kTPR) * kVPT)) {
    const size_t w_off = PAIR ? size_t(pair_row(row, half_n)) : size_t(row);
    src = (const device uint32_t*)(w_tile + w_off * (K * kBits / 8) +
                                   col * kBits / 8);
    q.advance(w_off * (K / Q::kGroup));
  }

  METAL_FUNC void fetch(const int kb) thread {
    const device uint32_t* ptr = src + kb * (G::kBK * kBits / 32);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kWords; i++) {
      raw[i] = ptr[i];
    }
    STEEL_PRAGMA_UNROLL
    for (short g = 0; g < kNG; g++) {
      p[g] = q.params((kb * G::kBK + col + g * kGV) / Q::kGroup);
    }
  }

  METAL_FUNC void fetch_tail(const int kb, const int k_valid) thread {
    const device uint32_t* ptr = src + kb * (G::kBK * kBits / 32);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kWords; i++) {
      if (col + i * kPer < k_valid) {
        raw[i] = ptr[i];
      }
    }
    STEEL_PRAGMA_UNROLL
    for (short g = 0; g < kNG; g++) {
      if (col + g * kGV < k_valid) {
        p[g] = q.params((kb * G::kBK + col + g * kGV) / Q::kGroup);
      }
    }
  }

  METAL_FUNC void store_words(threadgroup WT* Ws, const int k_valid) const
      thread {
    threadgroup WT* dst = Ws + row * kBKP + col;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kWords; i++) {
      if (col + i * kPer < k_valid) {
        vec<WT, kPer> v;
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < kPer; j++) {
          v[j] = Q::dq(p[i / kWPG], (raw[i] >> (kBits * j)) & kMask);
        }
        *(threadgroup vec<WT, kPer>*)(dst + i * kPer) = v;
      }
    }
  }

  METAL_FUNC void store(threadgroup WT* Ws) const thread {
    store_words(Ws, G::kBK);
  }

  METAL_FUNC void zero(threadgroup WT* Ws) const thread {
    threadgroup WT* dst = Ws + row * kBKP + col;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kVPT; i++) {
      dst[i] = WT(0);
    }
  }
};

struct Q4KQ {
  using WT = half;
  STEEL_CONST int kBits = 4;
  STEEL_CONST int kGroup = 32;
  struct P { float s; };
  METAL_FUNC static int row_bytes(int K) { return K / 256 * 144; }
  METAL_FUNC void advance(const size_t) thread {}
  const device uint8_t* up = nullptr;
  const device uint8_t* up_tile = nullptr;
};

template <typename G, bool PAIR>
struct TileLoader<Q4KQ, G, PAIR> {
  using WT = half;
  STEEL_CONST int kVPT = G::kVPT;
  STEEL_CONST int kBKP = G::kBK + 16 / sizeof(WT);
  static_assert(kVPT == 32, "a thread takes one 32-value sub-block");
  const device uint8_t* rowp;
  const short row;
  const short col;
  uint4 hdr;
  uint4 qa, qb;
  int kbf = 0;

  METAL_FUNC TileLoader(const device uint8_t* w_tile, const int K, thread const Q4KQ& q, const uint lid, const int half_n = 0) thread
      : row(short(lid / G::kTPR)), col(short((lid % G::kTPR) * kVPT)) {
    if (PAIR) {
      const bool is_up = ((row >> 4) & 1) != 0;
      const size_t r_in = size_t(((row >> 5) << 4) + (row & 15));
      rowp = (is_up ? q.up_tile : w_tile) + r_in * size_t(K / 256 * 144);
    } else {
      rowp = w_tile + size_t(row) * size_t(K / 256 * 144);
    }
  }
  METAL_FUNC int sub(const int kb) const thread { return (kb * G::kBK + col) / 32; }
  METAL_FUNC void fetch(const int kb) thread {
    kbf = kb;
    const int b = sub(kb);
    const device uint8_t* blk = rowp + (b / 8) * 144;
    hdr = *(const device uint4*)blk;
    const device uint8_t* qs = blk + 16 + ((b % 8) / 2) * 32;
    qa = *(const device uint4*)qs;
    qb = *(const device uint4*)(qs + 16);
  }
  METAL_FUNC void fetch_tail(const int kb, const int) thread { fetch(kb); }
  METAL_FUNC void store_words(threadgroup WT* Ws, const int, const int kb_unused = 0) const thread { }
  METAL_FUNC void store_kb(threadgroup WT* Ws, const int kb) const thread {
    const int b = sub(kb), g = b % 8;
    const float d = float(as_type<half>(ushort(hdr.x & 0xFFFFu)));
    const float dmin = float(as_type<half>(ushort(hdr.x >> 16)));
    const uint scw[3] = {hdr.y, hdr.z, hdr.w};
#define SCB(i) ((scw[(i) >> 2] >> (8u * ((i) & 3u))) & 0xFFu)
    uint sc, mn;
    if (g < 4) { sc = SCB(g) & 63u; mn = SCB(g + 4) & 63u; }
    else { sc = (SCB(g + 4) & 0xFu) | ((SCB(g - 4) & 0xC0u) >> 2); mn = (SCB(g + 4) >> 4) | ((SCB(g) & 0xC0u) >> 2); }
#undef SCB
    const float ds = d * float(sc), dm = dmin * float(mn);
    const uint sh = (g & 1) * 4u;
    threadgroup uint4* dst = (threadgroup uint4*)(Ws + row * kBKP + col);
    const uint q[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    for (int p = 0; p < 4; p++) {
      half v[8];
      for (int i = 0; i < 8; i++) {
        const uint w = q[(p * 8 + i) >> 2];
        v[i] = half(ds * float((w >> (8u * ((p * 8 + i) & 3) + sh)) & 0xFu) - dm);
      }
      dst[p] = uint4(as_type<uint>(half2(v[0], v[1])), as_type<uint>(half2(v[2], v[3])),
                     as_type<uint>(half2(v[4], v[5])), as_type<uint>(half2(v[6], v[7])));
    }
  }
  METAL_FUNC void store(threadgroup WT* Ws) const thread { store_kb(Ws, kbf); }
  METAL_FUNC void zero(threadgroup WT* Ws) const thread {
    threadgroup WT* dst = Ws + row * kBKP + col;
    for (short i = 0; i < kVPT; i++) dst[i] = WT(0);
  }
};

constant float routed_mxfp4_values[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};
static constant uchar routed_ksigns_iq2xs[128] = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};
static constant ulong routed_iq2xxs_grid[256] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
};
static inline float routed_e8m0_to_f32(uchar e) {
    const uint bits = e == 0 ? 0x00400000u : (uint)e << 23;
    return as_type<float>(bits);
}
template <typename DT = half>
struct MxQT {
  using WT = DT;
  STEEL_CONST int kBits = 4;
  STEEL_CONST int kGroup = 32;
  struct P { float s; };
  METAL_FUNC static int row_bytes(int K) { return K / 32 * 17; }
  METAL_FUNC void advance(const size_t) thread {}
  const device uint8_t* up = nullptr;
  const device uint8_t* up_tile = nullptr;
};
using MxQ = MxQT<half>;

template <typename DT, typename G, bool PAIR>
struct TileLoader<MxQT<DT>, G, PAIR> {
  using WT = DT;
  STEEL_CONST int kVPT = G::kVPT;
  STEEL_CONST int kBKP = G::kBK + 16 / sizeof(WT);
  static_assert(kVPT == 32, "a thread takes one 32-value block");
  const device uint8_t* rowp;
  const short row;
  const short col;
  uchar sc;
  uchar4 q0, q1, q2, q3;
  int kbf = 0;

  METAL_FUNC TileLoader(const device uint8_t* w_tile, const int K, thread const MxQT<DT>& q, const uint lid, const int half_n = 0) thread
      : row(short(lid / G::kTPR)), col(short((lid % G::kTPR) * kVPT)) {
    if (PAIR) {
      const bool is_up = ((row >> 4) & 1) != 0;
      const size_t r_in = size_t(((row >> 5) << 4) + (row & 15));
      rowp = (is_up ? q.up_tile : w_tile) + r_in * size_t(K / 32 * 17);
    } else {
      rowp = w_tile + size_t(row) * size_t(K / 32 * 17);
    }
  }
  METAL_FUNC void fetch(const int kb) thread {
    kbf = kb;
    const device uint8_t* blk = rowp + size_t((kb * G::kBK + col) / 32) * 17;
    sc = blk[0];
    const device packed_uchar4* qp = (const device packed_uchar4*)(blk + 1);
    q0 = uchar4(qp[0]);
    q1 = uchar4(qp[1]);
    q2 = uchar4(qp[2]);
    q3 = uchar4(qp[3]);
  }
  METAL_FUNC void fetch_tail(const int kb, const int) thread { fetch(kb); }
  METAL_FUNC void store_words(threadgroup WT* Ws, const int, const int kb_unused = 0) const thread { }
  METAL_FUNC void store(threadgroup WT* Ws) const thread {
    const float d = routed_e8m0_to_f32(sc);
    threadgroup uint4* dst = (threadgroup uint4*)(Ws + row * kBKP + col);
    const uchar4 qs[4] = { q0, q1, q2, q3 };
    STEEL_PRAGMA_UNROLL
    for (int p = 0; p < 2; p++) {
      const uchar4 a = qs[p * 2];
      const uchar4 b = qs[p * 2 + 1];
      DT lo[8], hi[8];
      STEEL_PRAGMA_UNROLL
      for (int i = 0; i < 4; i++) {
        lo[i]     = DT(d * routed_mxfp4_values[a[i] & 0xFu]);
        lo[4 + i] = DT(d * routed_mxfp4_values[b[i] & 0xFu]);
        hi[i]     = DT(d * routed_mxfp4_values[a[i] >> 4]);
        hi[4 + i] = DT(d * routed_mxfp4_values[b[i] >> 4]);
      }
      dst[p] = uint4(as_type<uint>(vec<DT, 2>(lo[0], lo[1])), as_type<uint>(vec<DT, 2>(lo[2], lo[3])),
                     as_type<uint>(vec<DT, 2>(lo[4], lo[5])), as_type<uint>(vec<DT, 2>(lo[6], lo[7])));
      dst[2 + p] = uint4(as_type<uint>(vec<DT, 2>(hi[0], hi[1])), as_type<uint>(vec<DT, 2>(hi[2], hi[3])),
                         as_type<uint>(vec<DT, 2>(hi[4], hi[5])), as_type<uint>(vec<DT, 2>(hi[6], hi[7])));
    }
  }
  METAL_FUNC void zero(threadgroup WT* Ws) const thread {
    threadgroup WT* dst = Ws + row * kBKP + col;
    for (short i = 0; i < kVPT; i++) dst[i] = WT(0);
  }
};

template <typename DT = half>
struct IQ2QT {
  using WT = DT;
  STEEL_CONST int kBits = 2;
  STEEL_CONST int kGroup = 32;
  struct P { float s; };
  METAL_FUNC static int row_bytes(int K) { return K / 256 * 66; }
  METAL_FUNC void advance(const size_t) thread {}
  const device uint8_t* up = nullptr;
  const device uint8_t* up_tile = nullptr;
};

template <typename DT, typename G, bool PAIR>
struct TileLoader<IQ2QT<DT>, G, PAIR> {
  using WT = DT;
  STEEL_CONST int kVPT = G::kVPT;
  STEEL_CONST int kBKP = G::kBK + 16 / sizeof(WT);
  static_assert(kVPT == 32, "a thread takes one 32-value iq2 sub-block");
  const device uint8_t* rowp;
  const short row;
  const short col;
  ushort d_bits;
  uint ag;
  uint auxs;

  METAL_FUNC TileLoader(const device uint8_t* w_tile, const int K, thread const IQ2QT<DT>& q, const uint lid, const int half_n = 0) thread
      : row(short(lid / G::kTPR)), col(short((lid % G::kTPR) * kVPT)) {
    if (PAIR) {
      const bool is_up = ((row >> 4) & 1) != 0;
      const size_t r_in = size_t(((row >> 5) << 4) + (row & 15));
      rowp = (is_up ? q.up_tile : w_tile) + r_in * size_t(K / 256 * 66);
    } else {
      rowp = w_tile + size_t(row) * size_t(K / 256 * 66);
    }
  }
  METAL_FUNC void fetch(const int kb) thread {
    const int b = (kb * G::kBK + col) / 32;
    const device uint8_t* blk = rowp + size_t(b >> 3) * 66;
    if (((kb * G::kBK) & 255) == 0) d_bits = *(const device ushort*)blk;
    const ushort4 q = ushort4(*(const device packed_ushort4*)(blk + 2 + (b & 7) * 8));
    ag = uint(q.x) | (uint(q.y) << 16);
    auxs = uint(q.z) | (uint(q.w) << 16);
  }
  METAL_FUNC void fetch_tail(const int kb, const int) thread {
    const int b = (kb * G::kBK + col) / 32;
    const device uint8_t* blk = rowp + size_t(b >> 3) * 66;
    d_bits = *(const device ushort*)blk;
    const ushort4 q = ushort4(*(const device packed_ushort4*)(blk + 2 + (b & 7) * 8));
    ag = uint(q.x) | (uint(q.y) << 16);
    auxs = uint(q.z) | (uint(q.w) << 16);
  }
  METAL_FUNC void store_words(threadgroup WT* Ws, const int, const int kb_unused = 0) const thread { }
  METAL_FUNC void store(threadgroup WT* Ws) const thread {
    const float dl = float(as_type<half>(d_bits)) * (0.5f + float(auxs >> 28)) * 0.25f;
    threadgroup uint4* dst = (threadgroup uint4*)(Ws + row * kBKP + col);
    STEEL_PRAGMA_UNROLL
    for (uint p = 0u; p < 4u; p++) {
      const ulong g = routed_iq2xxs_grid[(ag >> (8u * p)) & 0xFFu];
      const uint signs = routed_ksigns_iq2xs[(auxs >> (7u * p)) & 127u];
      DT v[8];
      STEEL_PRAGMA_UNROLL
      for (uint i = 0u; i < 8u; i++) {
        v[i] = DT(dl * float((g >> (8u * i)) & 0xFFu) * ((signs >> i) & 1u ? -1.0f : 1.0f));
      }
      dst[p] = uint4(as_type<uint>(vec<DT, 2>(v[0], v[1])), as_type<uint>(vec<DT, 2>(v[2], v[3])),
                     as_type<uint>(vec<DT, 2>(v[4], v[5])), as_type<uint>(vec<DT, 2>(v[6], v[7])));
    }
  }
  METAL_FUNC void zero(threadgroup WT* Ws) const thread {
    threadgroup WT* dst = Ws + row * kBKP + col;
    for (short i = 0; i < kVPT; i++) dst[i] = WT(0);
  }
};

template <typename DT = half>
struct Q2KQT {
  using WT = DT;
  STEEL_CONST int kBits = 2;
  STEEL_CONST int kGroup = 32;
  struct P { float s; };
  METAL_FUNC static int row_bytes(int K) { return K / 256 * 84; }
  METAL_FUNC void advance(const size_t) thread {}
  const device uint8_t* up = nullptr;
  const device uint8_t* up_tile = nullptr;
};

template <typename DT, typename G, bool PAIR>
struct TileLoader<Q2KQT<DT>, G, PAIR> {
  using WT = DT;
  STEEL_CONST int kVPT = G::kVPT;
  STEEL_CONST int kBKP = G::kBK + 16 / sizeof(WT);
  static_assert(kVPT == 32 && (G::kBK == 64 || G::kBK == 128), "q2k loader expects BK=64 or BK=128");
  const device uint8_t* rowp;
  const short row;
  const short col;
  const uint lane_c;
  uint4 sc;
  uint dm_bits;
  uint4 qa;
  int kbf = 0;

  METAL_FUNC TileLoader(const device uint8_t* w_tile, const int K, thread const Q2KQT<DT>& q, const uint lid, const int half_n = 0) thread
      : row(short(lid / G::kTPR)), col(short((lid % G::kTPR) * kVPT)), lane_c(lid % uint(G::kTPR)) {
    if (PAIR) {
      const bool is_up = ((row >> 4) & 1) != 0;
      const size_t r_in = size_t(((row >> 5) << 4) + (row & 15));
      rowp = (is_up ? q.up_tile : w_tile) + r_in * size_t(K / 256 * 84);
    } else {
      rowp = w_tile + size_t(row) * size_t(K / 256 * 84);
    }
  }
  METAL_FUNC void fetch(const int kb) thread {
    kbf = kb;
    if constexpr (G::kBK == 64) {
      const uint j = uint(kb) & 3u;
      const device uint8_t* blk = rowp + size_t(kb >> 2) * 84;
      if (j == 0u) {
        const device uint* sp = (const device uint*)blk;
        sc = uint4(sp[0], sp[1], sp[2], sp[3]);
        dm_bits = *(const device uint*)(blk + 80);
      }
      if ((j & 1u) == 0u) {
        const device uint* qp = (const device uint*)(blk + 16u + 32u * (j >> 1) + 16u * lane_c);
        qa = uint4(qp[0], qp[1], qp[2], qp[3]);
      }
    } else {
      const uint h = uint(kb) & 1u;
      const device uint8_t* blk = rowp + size_t(kb >> 1) * 84;
      if (h == 0u) {
        const device uint* sp = (const device uint*)blk;
        sc = uint4(sp[0], sp[1], sp[2], sp[3]);
        dm_bits = *(const device uint*)(blk + 80);
      }
      const device uint* qp = (const device uint*)(blk + 16u + 32u * h + 8u * lane_c);
      qa.x = qp[0];
      qa.y = qp[1];
    }
  }
  METAL_FUNC void fetch_tail(const int kb, const int) thread { fetch(kb); }
  METAL_FUNC void store_words(threadgroup WT* Ws, const int, const int kb_unused = 0) const thread { }
  METAL_FUNC void store(threadgroup WT* Ws) const thread {
    const float d = float(as_type<half>(ushort(dm_bits & 0xFFFFu)));
    const float dmin = float(as_type<half>(ushort(dm_bits >> 16)));
    if constexpr (G::kBK == 64) {
      const uint j = uint(kbf) & 3u;
      const uint scw = sc[j];
      const uint s0 = (scw >> (8u * lane_c)) & 0xFFu;
      const uint s1 = (scw >> (8u * (2u + lane_c))) & 0xFFu;
      const float ds0 = d * float(s0 & 0xFu), dm0 = dmin * float(s0 >> 4);
      const float ds1 = d * float(s1 & 0xFu), dm1 = dmin * float(s1 >> 4);
      const uint sh0 = (j & 1u) * 4u, sh1 = sh0 + 2u;
      threadgroup uint4* lo = (threadgroup uint4*)(Ws + row * kBKP + lane_c * 16u);
      threadgroup uint4* hi = (threadgroup uint4*)(Ws + row * kBKP + lane_c * 16u + 32u);
      const uint qw[4] = {qa.x, qa.y, qa.z, qa.w};
      STEEL_PRAGMA_UNROLL
      for (int p = 0; p < 2; p++) {
        const uint w0 = qw[2 * p], w1 = qw[2 * p + 1];
        DT vlo[8], vhi[8];
        STEEL_PRAGMA_UNROLL
        for (uint i = 0u; i < 4u; i++) {
          vlo[i]      = DT(ds0 * float((w0 >> (8u * i + sh0)) & 3u) - dm0);
          vlo[4u + i] = DT(ds0 * float((w1 >> (8u * i + sh0)) & 3u) - dm0);
          vhi[i]      = DT(ds1 * float((w0 >> (8u * i + sh1)) & 3u) - dm1);
          vhi[4u + i] = DT(ds1 * float((w1 >> (8u * i + sh1)) & 3u) - dm1);
        }
        lo[p] = uint4(as_type<uint>(vec<DT, 2>(vlo[0], vlo[1])), as_type<uint>(vec<DT, 2>(vlo[2], vlo[3])),
                      as_type<uint>(vec<DT, 2>(vlo[4], vlo[5])), as_type<uint>(vec<DT, 2>(vlo[6], vlo[7])));
        hi[p] = uint4(as_type<uint>(vec<DT, 2>(vhi[0], vhi[1])), as_type<uint>(vec<DT, 2>(vhi[2], vhi[3])),
                      as_type<uint>(vec<DT, 2>(vhi[4], vhi[5])), as_type<uint>(vec<DT, 2>(vhi[6], vhi[7])));
      }
    } else {
      const uint h = uint(kbf) & 1u;
      const uint scw0 = sc[2u * h], scw1 = sc[2u * h + 1u];
      const uint hb = lane_c >> 1;
      const uint sb[4] = {
        (scw0 >> (8u * hb)) & 0xFFu,
        (scw0 >> (8u * (2u + hb))) & 0xFFu,
        (scw1 >> (8u * hb)) & 0xFFu,
        (scw1 >> (8u * (2u + hb))) & 0xFFu,
      };
      const uint w0 = qa.x, w1 = qa.y;
      threadgroup WT* rdst = Ws + row * kBKP + lane_c * 8u;
      STEEL_PRAGMA_UNROLL
      for (uint p = 0u; p < 4u; p++) {
        const float ds = d * float(sb[p] & 0xFu), dm = dmin * float(sb[p] >> 4);
        const uint sh = p * 2u;
        DT v[8];
        STEEL_PRAGMA_UNROLL
        for (uint i = 0u; i < 4u; i++) {
          v[i]      = DT(ds * float((w0 >> (8u * i + sh)) & 3u) - dm);
          v[4u + i] = DT(ds * float((w1 >> (8u * i + sh)) & 3u) - dm);
        }
        *(threadgroup uint4*)(rdst + p * 32u) =
            uint4(as_type<uint>(vec<DT, 2>(v[0], v[1])), as_type<uint>(vec<DT, 2>(v[2], v[3])),
                  as_type<uint>(vec<DT, 2>(v[4], v[5])), as_type<uint>(vec<DT, 2>(v[6], v[7])));
      }
    }
  }
  METAL_FUNC void zero(threadgroup WT* Ws) const thread {
    threadgroup WT* dst = Ws + row * kBKP + col;
    for (short i = 0; i < kVPT; i++) dst[i] = WT(0);
  }
};

template <typename DT = half>
struct Q6KQT {
  using WT = DT;
  STEEL_CONST int kBits = 6;
  STEEL_CONST int kGroup = 32;
  struct P { float s; };
  METAL_FUNC static int row_bytes(int K) { return K / 256 * 210; }
  METAL_FUNC void advance(const size_t) thread {}
  const device uint8_t* up = nullptr;
  const device uint8_t* up_tile = nullptr;
};

template <typename DT, typename G, bool PAIR>
struct TileLoader<Q6KQT<DT>, G, PAIR> {
  using WT = DT;
  STEEL_CONST int kVPT = G::kVPT;
  STEEL_CONST int kBKP = G::kBK + 16 / sizeof(WT);
  static_assert(kVPT == 32 && (G::kBK == 64 || G::kBK == 128), "q6k loader expects BK=64 or BK=128");
  const device uint8_t* rowp;
  const short row;
  const short col;
  ushort4 ql[4];
  ushort4 qh[4];
  ushort sc_pair;
  ushort d_bits;
  int kbf = 0;

  METAL_FUNC TileLoader(const device uint8_t* w_tile, const int K, thread const Q6KQT<DT>& q, const uint lid, const int half_n = 0) thread
      : row(short(lid / G::kTPR)), col(short((lid % G::kTPR) * kVPT)) {
    if (PAIR) {
      const bool is_up = ((row >> 4) & 1) != 0;
      const size_t r_in = size_t(((row >> 5) << 4) + (row & 15));
      rowp = (is_up ? q.up_tile : w_tile) + r_in * size_t(K / 256 * 210);
    } else {
      rowp = w_tile + size_t(row) * size_t(K / 256 * 210);
    }
  }
  METAL_FUNC void fetch(const int kb) thread {
    kbf = kb;
    const int b = (kb * G::kBK + col) / 32;
    const device uint8_t* blk = rowp + size_t(b >> 3) * 210;
    const uint half128 = uint(b >> 2) & 1u;
    const uint q32 = uint(b) & 3u;
    const device packed_ushort4* qlp = (const device packed_ushort4*)(blk + half128 * 64u + (q32 & 1u) * 32u);
    const device packed_ushort4* qhp = (const device packed_ushort4*)(blk + 128u + half128 * 32u);
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < 4; i++) {
      ql[i] = ushort4(qlp[i]);
      qh[i] = ushort4(qhp[i]);
    }
    sc_pair = *(const device ushort*)(blk + 192u + half128 * 8u + q32 * 2u);
    d_bits = *(const device ushort*)(blk + 208u);
  }
  METAL_FUNC void fetch_tail(const int kb, const int) thread { fetch(kb); }
  METAL_FUNC void store_words(threadgroup WT* Ws, const int, const int kb_unused = 0) const thread { }
  METAL_FUNC void store(threadgroup WT* Ws) const thread {
    const int b = (kbf * G::kBK + col) / 32;
    const uint q32 = uint(b) & 3u;
    const uint ql_sh = (q32 >> 1) * 4u;
    const uint qh_sh = q32 * 2u;
    const float d = float(as_type<half>(d_bits));
    const float ds0 = d * float(char(sc_pair & 0xFFu));
    const float ds1 = d * float(char(sc_pair >> 8));
    threadgroup uint4* dst = (threadgroup uint4*)(Ws + row * kBKP + col);
    STEEL_PRAGMA_UNROLL
    for (int p = 0; p < 4; p++) {
      const float ds = p < 2 ? ds0 : ds1;
      const ushort4 lv = ql[p];
      const ushort4 hv = qh[p];
      DT v[8];
      STEEL_PRAGMA_UNROLL
      for (int i = 0; i < 4; i++) {
        const uint l0 = (uint(lv[i]) >> ql_sh) & 0xFu;
        const uint h0 = ((uint(hv[i]) >> qh_sh) & 3u) << 4;
        const uint l1 = (uint(lv[i] >> 8) >> ql_sh) & 0xFu;
        const uint h1 = ((uint(hv[i] >> 8) >> qh_sh) & 3u) << 4;
        v[2 * i]     = DT(ds * float(int(l0 | h0) - 32));
        v[2 * i + 1] = DT(ds * float(int(l1 | h1) - 32));
      }
      dst[p] = uint4(as_type<uint>(vec<DT, 2>(v[0], v[1])), as_type<uint>(vec<DT, 2>(v[2], v[3])),
                     as_type<uint>(vec<DT, 2>(v[4], v[5])), as_type<uint>(vec<DT, 2>(v[6], v[7])));
    }
  }
  METAL_FUNC void zero(threadgroup WT* Ws) const thread {
    threadgroup WT* dst = Ws + row * kBKP + col;
    for (short i = 0; i < kVPT; i++) dst[i] = WT(0);
  }
};

template <typename T, typename WT, int BKP, bool FULL, short kTM>
METAL_FUNC void sub_step(
    thread NAXTile<float, kTM, kTN>& Dtile,
    const device T* xn,
    const threadgroup WT* ws,
    const int K,
    const short sgp_sm) {
  NAXTile<WT, kTN, kTK> Btile;
  if constexpr (FULL) {
    NAXTile<T, kTM, kTK> Atile;

    volatile int compiler_barrier;

    Atile.load(xn, K);
    Btile.template load<WT, BKP, 1>(ws);

    tile_matmad_nax(
        Dtile,
        Atile,
        metal::bool_constant<false>{},
        Btile,
        metal::bool_constant<true>{});

    (void)compiler_barrier;
  } else {
    Btile.template load<WT, BKP, 1>(ws);
    STEEL_PRAGMA_UNROLL
    for (short mm = 0; mm < kTM; mm++) {
      if (mm * 16 < sgp_sm) {
        NAXTile<T, 1, kTK> Arow;
        Arow.load_safe(xn + mm * 16 * K, K, short2(kSK, sgp_sm - mm * 16));
        STEEL_PRAGMA_UNROLL
        for (short nn = 0; nn < kTN; nn += 2) {
          STEEL_PRAGMA_UNROLL
          for (short kk = 0; kk < kTK; kk++) {
            BaseNAXFrag::mma(
                Dtile.frag_at(mm, nn),
                Dtile.frag_at(mm, nn + 1),
                Arow.frag_at(0, kk),
                metal::bool_constant<false>{},
                Btile.frag_at(nn, kk),
                Btile.frag_at(nn + 1, kk),
                metal::bool_constant<true>{});
          }
        }
      }
    }
  }
}

template <typename T, short R, short kTM>
METAL_FUNC void load_a_map(
    thread NAXTile<T, R, kTK>& A,
    const device T* xk,
    const thread uint (&a_off)[kTM][2],
    const short i0) {
  STEEL_PRAGMA_UNROLL
  for (short r = 0; r < R; r++) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; h++) {
      const device T* xp = xk + a_off[i0 + r][h];
      STEEL_PRAGMA_UNROLL
      for (short kk = 0; kk < kTK; kk++) {
        const vec<T, 4> v = *(const device vec<T, 4>*)(xp + kk * 16);
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; c++) {
          A.frag_at(r, kk)[h * 4 + c] = v[c];
        }
      }
    }
  }
}

template <typename T, typename WT, int BKP, bool FULL, short kTM>
METAL_FUNC void sub_step_map(
    thread NAXTile<float, kTM, kTN>& Dtile,
    const device T* xk,
    const thread uint (&a_off)[kTM][2],
    const threadgroup WT* ws,
    const short sgp_sm) {
  NAXTile<WT, kTN, kTK> Btile;
  if constexpr (FULL) {
    NAXTile<T, kTM, kTK> Atile;

    volatile int compiler_barrier;

    load_a_map<T, kTM, kTM>(Atile, xk, a_off, 0);
    Btile.template load<WT, BKP, 1>(ws);

    tile_matmad_nax(
        Dtile,
        Atile,
        metal::bool_constant<false>{},
        Btile,
        metal::bool_constant<true>{});

    (void)compiler_barrier;
  } else {
    const short2 sc = BaseNAXFrag::get_coord();
    Btile.template load<WT, BKP, 1>(ws);
    STEEL_PRAGMA_UNROLL
    for (short mm = 0; mm < kTM; mm++) {
      if (mm * 16 < sgp_sm) {
        NAXTile<T, 1, kTK> Arow;
        load_a_map<T, 1, kTM>(Arow, xk, a_off, mm);
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < 2; h++) {
          if (mm * 16 + h * 8 + sc.y >= sgp_sm) {
            STEEL_PRAGMA_UNROLL
            for (short kk = 0; kk < kTK; kk++) {
              STEEL_PRAGMA_UNROLL
              for (short c = 0; c < 4; c++) {
                Arow.frag_at(0, kk)[h * 4 + c] = T(0);
              }
            }
          }
        }
        STEEL_PRAGMA_UNROLL
        for (short nn = 0; nn < kTN; nn += 2) {
          STEEL_PRAGMA_UNROLL
          for (short kk = 0; kk < kTK; kk++) {
            BaseNAXFrag::mma(
                Dtile.frag_at(mm, nn),
                Dtile.frag_at(mm, nn + 1),
                Arow.frag_at(0, kk),
                metal::bool_constant<false>{},
                Btile.frag_at(nn, kk),
                Btile.frag_at(nn + 1, kk),
                metal::bool_constant<true>{});
          }
        }
      }
    }
  }
}

template <short kTM>
METAL_FUNC void map_rows(
    thread uint (&a_off)[kTM][2],
    const device uint32_t* rmap,
    const int row_start,
    const int tile_rows,
    const int m0,
    const int K) {
  const short2 sc = BaseNAXFrag::get_coord();
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kTM; i++) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; h++) {
      const int r = min(m0 + i * 16 + h * 8 + int(sc.y), tile_rows - 1);
      a_off[i][h] = rmap[row_start + r] * uint(K) + uint(sc.x);
    }
  }
}

template <
    typename T,
    typename Q,
    typename G,
    bool ALIGN_N,
    bool ALIGN_K,
    int EPI = 0,
    bool MAP = false>
METAL_FUNC void gather_seg(
    const device T* x,
    const device uint32_t* rmap,
    const device uint8_t* w,
    thread Q& q,
    const uint4 desc,
    const int y_col,
    device T* y,
    const int N,
    const int K,
    threadgroup typename Q::WT* Ws,
    const uint sgid,
    const uint lane,
    const T limit = T(0)) {
  using WT = typename Q::WT;
  constexpr short kSM = G::kSM;
  constexpr short kTM = G::kTM;
  constexpr bool kPair = (EPI == 1 || EPI == 2);
  static_assert(!kPair || ALIGN_N, "paired gate/up tiles are full");
  constexpr int BKP = G::kBK + 16 / sizeof(WT);
  const int row_start = int(desc.x);
  const uint32_t expert = desc.y;
  const int rows = int(desc.z);

  const int K_w = Q::row_bytes(K);
  const int K_g = K / Q::kGroup;
  const int K_it = K / G::kBK;
  const short tgp_bn = ALIGN_N ? short(kBN) : short(min(kBN, N - y_col));
  const int k_remain = K - K_it * G::kBK;
  const int half_n = N / 2;
  const int w_col = kPair ? y_col / 2 : y_col;
  const int ldy = kPair ? half_n : N;

  const size_t w_row = size_t(expert) * N + w_col;
  q.advance(w_row * K_g);
  TileLoader<Q, G, kPair> loader(
      w + w_row * K_w, K, q, sgid * 32 + lane, half_n);
  const bool loads = G::kLT == G::kThreads || sgid * 32 + lane < uint(G::kLT);
  const bool row_live = ALIGN_N || loader.row < tgp_bn;

  if constexpr (!MAP) {
    x += size_t(row_start) * K;
  }
  y += size_t(row_start) * ldy + w_col;

  const short tm = kSM * short(sgid / kWN);
  const short tn = kSN * short(sgid % kWN);
  const short sgp_sm = short(min(int(kSM), max(0, rows - int(tm))));
  const short sgp_sn =
      ALIGN_N ? kSN : short(min(int(kSN), max(0, N - (y_col + tn))));
  const bool sg_active = sgp_sm > 0;
  uint a_off[kTM][2];
  if constexpr (MAP) {
    map_rows<kTM>(a_off, rmap, row_start, rows, int(tm), K);
  }

  NAXTile<float, kTM, kTN> Dtile;
  Dtile.clear();
  const device T* xn = MAP ? x : x + tm * K;
  const threadgroup WT* ws = Ws + tn * BKP;

  dispatch_bool(sgp_sm == kSM, [&](auto kAlignedM) {
    for (int k = 0; k < K_it; k++) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (loads) {
        if (row_live) {
          loader.fetch(k);
          loader.store(Ws);
        } else {
          loader.zero(Ws);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      STEEL_PRAGMA_NO_UNROLL
      for (int kk1 = 0; kk1 < G::kBK; kk1 += kSK) {
        if (sg_active) {
          if constexpr (MAP) {
            sub_step_map<T, WT, BKP, kAlignedM.value, kTM>(
                Dtile, xn + kk1, a_off, ws + kk1, sgp_sm);
          } else {
            sub_step<T, WT, BKP, kAlignedM.value, kTM>(
                Dtile, xn + kk1, ws + kk1, K, sgp_sm);
          }
        }
      }
      xn += G::kBK;
    }

    if (!ALIGN_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (loads) {
        if (row_live) {
          loader.fetch_tail(K_it, k_remain);
          loader.store_words(Ws, k_remain);
        } else {
          loader.zero(Ws);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      STEEL_PRAGMA_NO_UNROLL
      for (int kk1 = 0; kk1 < k_remain; kk1 += kSK) {
        if (sg_active) {
          if constexpr (MAP) {
            sub_step_map<T, WT, BKP, kAlignedM.value, kTM>(
                Dtile, xn + kk1, a_off, ws + kk1, sgp_sm);
          } else {
            sub_step<T, WT, BKP, kAlignedM.value, kTM>(
                Dtile, xn + kk1, ws + kk1, K, sgp_sm);
          }
        }
      }
    }

    if constexpr (kPair) {
      if (sg_active) {
        store_act<T, EPI>(
            Dtile, y + tm * ldy + tn / 2, ldy, int(sgp_sm), limit);
      }
    } else if (kAlignedM.value && sgp_sn == kSN) {
      Dtile.store(y + tm * N + tn, N);
    } else if (sg_active) {
      Dtile.store_safe(y + tm * N + tn, N, short2(sgp_sn, sgp_sm));
    }
  });
}

template <typename T, typename Q, typename G, int EPI = 0, bool MAP = false>
METAL_FUNC void gather_db(
    const device T* x,
    const device uint32_t* rmap,
    const device uint8_t* w,
    thread Q& q,
    const uint4 desc,
    const int y_col,
    device T* y,
    const int N,
    const int K,
    threadgroup typename Q::WT* Ws,
    const uint sgid,
    const uint lane,
    const T limit = T(0)) {
  using WT = typename Q::WT;
  constexpr short kSM = G::kSM;
  constexpr short kTM = G::kTM;
  static_assert(G::kBK == 64, "db runs 64-deep K steps");
  constexpr bool kPair = EPI != 0;
  constexpr int BKP = G::kBK + 16 / sizeof(WT);
  constexpr int kTile = kBN * BKP;
  const int row_start = int(desc.x);
  const uint32_t expert = desc.y;
  const int tile_rows = int(desc.z);

  const int K_w = Q::row_bytes(K);
  const int K_g = K / Q::kGroup;
  const int K_it = K / G::kBK;
  const int half_n = N / 2;
  const int w_col = kPair ? y_col / 2 : y_col;

  const size_t w_row = size_t(expert) * N + w_col;
  q.advance(w_row * K_g);
  TileLoader<Q, G, kPair> loader(
      w + w_row * K_w, K, q, sgid * 32 + lane, half_n);
  const bool loads = G::kLT == G::kThreads || sgid * 32 + lane < uint(G::kLT);

  const int m0 = kSM * int(sgid / kWN);
  const int rows = min(int(kSM), tile_rows - m0);
  const device T* xs = MAP
      ? x
      : x + size_t(row_start + max(0, min(m0, tile_rows - 1))) * K;

  const short2 sc = BaseNAXFrag::get_coord();
  metal::conditional_t<MAP, uint, int> x_off[kTM][2];
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kTM; i++) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; h++) {
      const int r = min(int(i * 16 + sc.y + h * 8), max(rows, 1) - 1);
      if constexpr (MAP) {
        x_off[i][h] = rmap[row_start + min(m0 + r, tile_rows - 1)] * uint(K) +
            uint(sc.x);
      } else {
        x_off[i][h] = r * K + sc.x;
      }
    }
  }
  const short m_frags = rows > 0 ? short((rows + 15) / 16) : short(0);
  const threadgroup WT* wsg = Ws + (sgid % kWN) * kSN * BKP;

  NAXTile<float, kTM, kTN> D;
  D.clear();

  if (loads) {
    loader.fetch(0);
    loader.store(Ws);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int kb = 0; kb < K_it; kb++) {
    const bool more = kb + 1 < K_it;
    if (more && loads) {
      loader.fetch(kb + 1);
    }
    const threadgroup WT* wb = wsg + (kb & 1) * kTile;
    STEEL_PRAGMA_UNROLL
    for (short kk1 = 0; kk1 < G::kBK; kk1 += kSK) {
      NAXTile<WT, kTN, 2> Btile;
      Btile.template load<WT, BKP, 1>(wb + kk1);
      const int k = kb * G::kBK + kk1;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kTM; i++) {
        if (i < m_frags) {
          NAXTile<T, 1, 2> Atile;
          STEEL_PRAGMA_UNROLL
          for (short h = 0; h < 2; h++) {
            const device T* xp = xs + x_off[i][h] + k;
            const vec<T, 4> a0 = *(const device vec<T, 4>*)(xp);
            const vec<T, 4> a1 = *(const device vec<T, 4>*)(xp + 16);
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; c++) {
              Atile.frag_at(0, 0)[h * 4 + c] = a0[c];
              Atile.frag_at(0, 1)[h * 4 + c] = a1[c];
            }
          }
          STEEL_PRAGMA_UNROLL
          for (short kk = 0; kk < 2; kk++) {
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < kTN; j += 2) {
              BaseNAXFrag::mma(
                  D.frag_at(i, j),
                  D.frag_at(i, j + 1),
                  Atile.frag_at(0, kk),
                  metal::bool_constant<false>{},
                  Btile.frag_at(j, kk),
                  Btile.frag_at(j + 1, kk),
                  metal::bool_constant<true>{});
            }
          }
        }
      }
    }
    if (more && loads) {
      loader.store(Ws + ((kb + 1) & 1) * kTile);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if constexpr (kPair) {
    if (rows > 0) {
      store_act<T, EPI>(
          D,
          y + size_t(row_start + m0) * half_n + w_col + (kSN / 2) * (sgid % kWN),
          half_n,
          rows,
          limit);
    }
  } else {
    device T* yb = y + size_t(row_start + m0) * N + y_col + kSN * (sgid % kWN);
    if (rows >= kSM) {
      D.store(yb, N);
    } else if (rows > 0) {
      D.store_safe(yb, N, short2(kSN, short(rows)));
    }
  }
}

template <int GX>
METAL_FUNC bool tile_of(
    const device uint32_t* tiles,
    const uint tile_count,
    const uint3 tid,
    const int N,
    thread uint4& desc,
    thread int& y_col) {
  uint t;
  uint c;
  if constexpr (GX > 0) {
    const uint n_cols = uint((N + kBN - 1) / kBN);
    t = (tid.y / n_cols) * GX + tid.x;
    c = tid.y % n_cols;
  } else {
    t = tid.y;
    c = tid.x;
  }
  if (t >= tile_count) {
    return false;
  }
  desc = *((const device uint4*)tiles + t);
  y_col = int(c) * kBN;
  return true;
}

static inline float routed_sigmoid(float x) {
    if (x >= 0.0f) {
        const float e = exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = exp(x);
    return e / (1.0f + e);
}
static inline float routed_silu(float x) {
    return x * routed_sigmoid(x);
}

template <
    typename T,
    typename Q,
    typename G,
    bool ALIGN_N,
    bool ALIGN_K,
    int EPI = 0,
    bool MAP = false,
    bool OUT_BF16 = false>
METAL_FUNC void routed_seg(
    const device T* x,
    const device uint32_t* rmap,
    const device uint8_t* w,
    thread Q& q,
    const uint4 desc,
    const int y_col,
    device T* y,
    const int N,
    const int K,
    threadgroup typename Q::WT* Ws,
    const uint sgid,
    const uint lane,
    const T limit,
    const device int32_t* list,
    device float* part,
    const uint n_slots,
    const uint n_out,
    device half* midh = nullptr,
    const float flimit = 0.0f,
    const device float* weights = nullptr) {
  using WT = typename Q::WT;
  constexpr short kSM = G::kSM;
  constexpr short kTM = G::kTM;
  constexpr bool kPair = (EPI == 1 || EPI == 2);
  static_assert(!kPair || ALIGN_N, "paired gate/up tiles are full");
  constexpr int BKP = G::kBK + 16 / sizeof(WT);
  const int row_start = int(desc.x);
  const uint32_t expert = desc.y;
  const int rows = int(desc.z);

  const int K_w = Q::row_bytes(K);
  const int K_g = K / Q::kGroup;
  const int K_it = K / G::kBK;
  const short tgp_bn = ALIGN_N ? short(kBN) : short(min(kBN, N - y_col));
  const int k_remain = K - K_it * G::kBK;
  const int half_n = N / 2;
  const int w_col = kPair ? y_col / 2 : y_col;
  const int ldy = kPair ? half_n : N;

  const size_t w_row = size_t(expert) * N + w_col;
  q.advance(w_row * K_g);
  if constexpr (kPair) {
    q.up_tile = q.up + w_row * K_w;
  }
  TileLoader<Q, G, kPair> loader(
      w + w_row * K_w, K, q, sgid * 32 + lane, half_n);
  const bool loads = G::kLT == G::kThreads || sgid * 32 + lane < uint(G::kLT);
  const bool row_live = ALIGN_N || loader.row < tgp_bn;

  if constexpr (!MAP) {
    x += size_t(row_start) * K;
  }
  y += size_t(row_start) * ldy + w_col;

  const short tm = kSM * short(sgid / kWN);
  const short tn = kSN * short(sgid % kWN);
  const short sgp_sm = short(min(int(kSM), max(0, rows - int(tm))));
  const short sgp_sn =
      ALIGN_N ? kSN : short(min(int(kSN), max(0, N - (y_col + tn))));
  const bool sg_active = sgp_sm > 0;
  uint a_off[kTM][2];
  if constexpr (MAP) {
    map_rows<kTM>(a_off, rmap, row_start, rows, int(tm), K);
  }

  NAXTile<float, kTM, kTN> Dtile;
  Dtile.clear();
  const device T* xn = MAP ? x : x + tm * K;
  const threadgroup WT* ws = Ws + tn * BKP;

  const bool aligned_m = sgp_sm == kSM;
  for (int k = 0; k < K_it; k++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (loads) {
      if (row_live) {
        loader.fetch(k);
        loader.store(Ws);
      } else {
        loader.zero(Ws);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
      if (aligned_m) {
        STEEL_PRAGMA_NO_UNROLL
        for (int kk1 = 0; kk1 < G::kBK; kk1 += kSK) {
          if constexpr (MAP) {
            sub_step_map<T, WT, BKP, true, kTM>(
                Dtile, xn + kk1, a_off, ws + kk1, sgp_sm);
          } else {
            sub_step<T, WT, BKP, true, kTM>(
                Dtile, xn + kk1, ws + kk1, K, sgp_sm);
          }
        }
      } else {
        STEEL_PRAGMA_NO_UNROLL
        for (int kk1 = 0; kk1 < G::kBK; kk1 += kSK) {
          if constexpr (MAP) {
            sub_step_map<T, WT, BKP, false, kTM>(
                Dtile, xn + kk1, a_off, ws + kk1, sgp_sm);
          } else {
            sub_step<T, WT, BKP, false, kTM>(
                Dtile, xn + kk1, ws + kk1, K, sgp_sm);
          }
        }
      }
    }
    xn += G::kBK;
  }

  if (!ALIGN_K) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (loads) {
      if (row_live) {
        loader.fetch_tail(K_it, k_remain);
        loader.store_words(Ws, k_remain);
      } else {
        loader.zero(Ws);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
      if (aligned_m) {
        STEEL_PRAGMA_NO_UNROLL
        for (int kk1 = 0; kk1 < k_remain; kk1 += kSK) {
          if constexpr (MAP) {
            sub_step_map<T, WT, BKP, true, kTM>(
                Dtile, xn + kk1, a_off, ws + kk1, sgp_sm);
          } else {
            sub_step<T, WT, BKP, true, kTM>(
                Dtile, xn + kk1, ws + kk1, K, sgp_sm);
          }
        }
      } else {
        STEEL_PRAGMA_NO_UNROLL
        for (int kk1 = 0; kk1 < k_remain; kk1 += kSK) {
          if constexpr (MAP) {
            sub_step_map<T, WT, BKP, false, kTM>(
                Dtile, xn + kk1, a_off, ws + kk1, sgp_sm);
          } else {
            sub_step<T, WT, BKP, false, kTM>(
                Dtile, xn + kk1, ws + kk1, K, sgp_sm);
          }
        }
      }
    }
  }

  if constexpr (kPair) {
    if (sg_active) {
      const short2 sc = BaseNAXFrag::get_coord();
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kTM; i++) {
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < 2; h++) {
          const int rl = int(tm) + i * 16 + h * 8 + sc.y;
          if (rl - int(tm) >= int(sgp_sm)) continue;
          const thread auto& fg = Dtile.frag_at(i, 0);
          const thread auto& fu = Dtile.frag_at(i, 1);
          float4 v;
          STEEL_PRAGMA_UNROLL
          for (short c = 0; c < 4; c++) {
            const float gv = fg[h * 4 + c], uv = fu[h * 4 + c];
            v[c] = flimit > 1.0e-6f ? routed_silu(min(gv, flimit)) * clamp(uv, -flimit, flimit) : routed_silu(gv) * uv;
          }
          const int oc = tn / 2 + sc.x;
          *(device half4*)(y + size_t(rl) * ldy + oc) = half4(v);
          if (midh) {
            const uint pr = uint(list[rl]);
            const size_t o = (size_t(pr / n_slots) * n_out + pr % n_slots) * size_t(ldy) + w_col + oc;
            *(device float4*)(part + o) = v;
            *(device half4*)(midh + o) = half4(v);
          }
        }
      }
    }
  } else if constexpr (EPI == 3) {
    if (sg_active) {
      const short2 sc = BaseNAXFrag::get_coord();
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kTM; i++) {
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < 2; h++) {
          const int rl = int(tm) + i * 16 + h * 8 + sc.y;
          if (rl - int(tm) >= int(sgp_sm)) continue;
          device T* dst = y + size_t(rl) * size_t(N) + tn + sc.x;
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < kTN; j++) {
            const thread auto& f = Dtile.frag_at(i, j);
            vec<T, 4> v;
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; c++) {
              float av = float(T(f[h * 4 + c]));
              if (float(limit) > 1.0e-6f) av = float(limit) * tanh(av / float(limit));
              const float a = fmax(av, 0.0f);
              v[c] = T(a * a);
            }
            *(device vec<T, 4>*)(dst + j * 16) = v;
          }
        }
      }
    }
  } else if (sg_active) {
    const short2 sc = BaseNAXFrag::get_coord();
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kTM; i++) {
      STEEL_PRAGMA_UNROLL
      for (short h = 0; h < 2; h++) {
        const int rl = int(tm) + i * 16 + h * 8 + sc.y;
        if (rl - int(tm) >= int(sgp_sm)) continue;
        const uint pr = uint(list[rl]);
        const size_t base_idx = (size_t(pr / n_slots) * n_out + pr % n_slots) * size_t(N) + y_col + tn + sc.x;
        if constexpr (OUT_BF16) {
          const float wv = weights ? weights[pr] : 1.0f;
          device bfloat* dst = (device bfloat*)part + base_idx;
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < kTN; j++) {
            const thread auto& f = Dtile.frag_at(i, j);
            *(device bfloat4*)(dst + j * 16) = bfloat4(float4(f[h * 4], f[h * 4 + 1], f[h * 4 + 2], f[h * 4 + 3]) * wv);
          }
        } else {
          device float* dst = part + base_idx;
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < kTN; j++) {
            const thread auto& f = Dtile.frag_at(i, j);
            *(device float4*)(dst + j * 16) = float4(f[h * 4], f[h * 4 + 1], f[h * 4 + 2], f[h * 4 + 3]);
          }
        }
      }
    }
  }
}


}

struct ds4_routed_args {
    uint32_t n_tokens, n_slots, n_out, in_dim, out_rows, weight_type, row_bytes, list_cap;
    uint64_t expert_bytes;
    uint32_t n_expert, tiles_per_launch, tail_base, expert_major, expert_first, pad;
    float clamp_scale;
};

template <int BM>
[[kernel]] void kernel_core_moe_routed_tiles_t(
        constant ds4_routed_args &a [[buffer(0)]],
        const device int32_t *counts [[buffer(1)]],
        const device uint32_t *offs [[buffer(2)]],
        device uint4 *tiles [[buffer(3)]],
        device uint32_t *tile_count [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sums[32];
    threadgroup uint total;
    const uint e = tid;
    const uint c = e < a.n_expert ? uint(counts[e]) : 0u;
    const uint n = (c + BM - 1) / BM;
    const uint pre = simd_prefix_exclusive_sum(n);
    const uint tot = simd_sum(n);
    if (lane == 0) sums[sg] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const uint v = sums[lane];
        const uint p = simd_prefix_exclusive_sum(v);
        const uint all = simd_sum(v);
        sums[lane] = p;
        if (lane == 0) total = all;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint base = sums[sg] + pre;
    for (uint t = 0; t < n; t++) {
        tiles[base + t] = uint4(offs[e] + t * BM, e, min(uint(BM), c - t * BM), t * BM);
    }
    if (tid == 0) tile_count[0] = total;
}
template [[host_name("kernel_core_moe_routed_tiles32")]] [[kernel]] decltype(kernel_core_moe_routed_tiles_t<32>) kernel_core_moe_routed_tiles_t<32>;
template [[host_name("kernel_core_moe_routed_tiles64")]] [[kernel]] decltype(kernel_core_moe_routed_tiles_t<64>) kernel_core_moe_routed_tiles_t<64>;
template [[host_name("kernel_core_moe_routed_tiles128")]] [[kernel]] decltype(kernel_core_moe_routed_tiles_t<128>) kernel_core_moe_routed_tiles_t<128>;

template <int BM, int BK, int GX, int PAD, typename QT = omlx_gqmm::Q4KQ>
[[kernel]] void kernel_core_moe_routed_down_q4k_t(
        constant ds4_routed_args &a [[buffer(0)]],
        const device uint8_t *down_base [[buffer(1)]],
        const device int32_t *lists [[buffer(2)]],
        const device int32_t *counts [[buffer(3)]],
        const device typename QT::WT *mids [[buffer(4)]],
        device float *part [[buffer(5)]],
        const device uint32_t *offs [[buffer(6)]],
        const device uint32_t *tiles [[buffer(7)]],
        const device uint32_t *tile_count [[buffer(8)]],
        uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
        uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
        uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {
    using Q = QT;
    using T = typename Q::WT;
    using G = omlx_gqmm::Geo<BM, BK>;
    constexpr int BKP = BK + 16 / sizeof(T);
    threadgroup T Ws[omlx_gqmm::kBN * BKP + PAD / sizeof(T)];
    uint4 desc;
    int y_col;
    if (!omlx_gqmm::tile_of<GX>(tiles, tile_count[0], threadgroup_position_in_grid, int(a.out_rows), desc, y_col)) {
        return;
    }
    const uint e = desc.y;
    const device uint8_t *w = down_base + uint64_t(e - a.expert_first) * a.expert_bytes;
    Q q{};
    omlx_gqmm::routed_seg<T, Q, G, true, true>(
        mids, (const device uint32_t *)nullptr, w, q, uint4(desc.x, 0u, desc.z, 0u), y_col, (device T *)part,
        int(a.out_rows), int(a.in_dim), Ws, simdgroup_index_in_threadgroup, thread_index_in_simdgroup, T(0),
        lists + uint64_t(e) * a.list_cap + desc.w, part, a.n_slots, a.n_out);
}
template [[host_name("kernel_core_moe_routed_down_q4k_32")]] [[kernel]] decltype(kernel_core_moe_routed_down_q4k_t<32, 64, 0, 0>) kernel_core_moe_routed_down_q4k_t<32, 64, 0, 0>;
template [[host_name("kernel_core_moe_routed_down_q4k_64")]] [[kernel]] decltype(kernel_core_moe_routed_down_q4k_t<64, 64, 0, 0>) kernel_core_moe_routed_down_q4k_t<64, 64, 0, 0>;
template [[host_name("kernel_core_moe_routed_down_q4k_128")]] [[kernel]] decltype(kernel_core_moe_routed_down_q4k_t<128, 128, 32, 8192>) kernel_core_moe_routed_down_q4k_t<128, 128, 32, 8192>;
template [[host_name("kernel_core_moe_routed_down_mx_32")]] [[kernel]] decltype(kernel_core_moe_routed_down_q4k_t<32, 64, 0, 0, omlx_gqmm::MxQ>) kernel_core_moe_routed_down_q4k_t<32, 64, 0, 0, omlx_gqmm::MxQ>;
template [[host_name("kernel_core_moe_routed_down_mx_64")]] [[kernel]] decltype(kernel_core_moe_routed_down_q4k_t<64, 64, 0, 0, omlx_gqmm::MxQ>) kernel_core_moe_routed_down_q4k_t<64, 64, 0, 0, omlx_gqmm::MxQ>;
template [[host_name("kernel_core_moe_routed_down_mx_128")]] [[kernel]] decltype(kernel_core_moe_routed_down_q4k_t<128, 128, 32, 8192, omlx_gqmm::MxQ>) kernel_core_moe_routed_down_q4k_t<128, 128, 32, 8192, omlx_gqmm::MxQ>;
template [[host_name("kernel_core_moe_routed_down_iq2_32")]] [[kernel]] decltype(kernel_core_moe_routed_down_q4k_t<32, 64, 0, 0, omlx_gqmm::IQ2QT<half>>) kernel_core_moe_routed_down_q4k_t<32, 64, 0, 0, omlx_gqmm::IQ2QT<half>>;
template [[host_name("kernel_core_moe_routed_down_iq2_64")]] [[kernel]] decltype(kernel_core_moe_routed_down_q4k_t<64, 64, 0, 0, omlx_gqmm::IQ2QT<half>>) kernel_core_moe_routed_down_q4k_t<64, 64, 0, 0, omlx_gqmm::IQ2QT<half>>;
template [[host_name("kernel_core_moe_routed_down_iq2_128")]] [[kernel]] decltype(kernel_core_moe_routed_down_q4k_t<128, 128, 32, 8192, omlx_gqmm::IQ2QT<half>>) kernel_core_moe_routed_down_q4k_t<128, 128, 32, 8192, omlx_gqmm::IQ2QT<half>>;
template [[host_name("kernel_core_moe_routed_down_q2k_32")]] [[kernel]] decltype(kernel_core_moe_routed_down_q4k_t<32, 64, 0, 0, omlx_gqmm::Q2KQT<half>>) kernel_core_moe_routed_down_q4k_t<32, 64, 0, 0, omlx_gqmm::Q2KQT<half>>;
template [[host_name("kernel_core_moe_routed_down_q2k_64")]] [[kernel]] decltype(kernel_core_moe_routed_down_q4k_t<64, 64, 0, 0, omlx_gqmm::Q2KQT<half>>) kernel_core_moe_routed_down_q4k_t<64, 64, 0, 0, omlx_gqmm::Q2KQT<half>>;
template [[host_name("kernel_core_moe_routed_down_q2k_128")]] [[kernel]] decltype(kernel_core_moe_routed_down_q4k_t<128, 128, 32, 8192, omlx_gqmm::Q2KQT<half>>) kernel_core_moe_routed_down_q4k_t<128, 128, 32, 8192, omlx_gqmm::Q2KQT<half>>;
template [[host_name("kernel_core_moe_routed_down_bf16_iq2_32")]] [[kernel]] decltype(kernel_core_moe_routed_down_q4k_t<32, 64, 0, 0, omlx_gqmm::IQ2QT<bfloat>>) kernel_core_moe_routed_down_q4k_t<32, 64, 0, 0, omlx_gqmm::IQ2QT<bfloat>>;
template [[host_name("kernel_core_moe_routed_down_bf16_iq2_64")]] [[kernel]] decltype(kernel_core_moe_routed_down_q4k_t<64, 64, 0, 0, omlx_gqmm::IQ2QT<bfloat>>) kernel_core_moe_routed_down_q4k_t<64, 64, 0, 0, omlx_gqmm::IQ2QT<bfloat>>;
template [[host_name("kernel_core_moe_routed_down_bf16_iq2_128")]] [[kernel]] decltype(kernel_core_moe_routed_down_q4k_t<128, 128, 32, 8192, omlx_gqmm::IQ2QT<bfloat>>) kernel_core_moe_routed_down_q4k_t<128, 128, 32, 8192, omlx_gqmm::IQ2QT<bfloat>>;
template [[host_name("kernel_core_moe_routed_down_bf16_q2k_32")]] [[kernel]] decltype(kernel_core_moe_routed_down_q4k_t<32, 64, 0, 0, omlx_gqmm::Q2KQT<bfloat>>) kernel_core_moe_routed_down_q4k_t<32, 64, 0, 0, omlx_gqmm::Q2KQT<bfloat>>;
template [[host_name("kernel_core_moe_routed_down_bf16_q2k_64")]] [[kernel]] decltype(kernel_core_moe_routed_down_q4k_t<64, 64, 0, 0, omlx_gqmm::Q2KQT<bfloat>>) kernel_core_moe_routed_down_q4k_t<64, 64, 0, 0, omlx_gqmm::Q2KQT<bfloat>>;
template [[host_name("kernel_core_moe_routed_down_bf16_q2k_128")]] [[kernel]] decltype(kernel_core_moe_routed_down_q4k_t<128, 128, 32, 8192, omlx_gqmm::Q2KQT<bfloat>>) kernel_core_moe_routed_down_q4k_t<128, 128, 32, 8192, omlx_gqmm::Q2KQT<bfloat>>;
template [[host_name("kernel_core_moe_routed_down_bf16_mx_32")]] [[kernel]] decltype(kernel_core_moe_routed_down_q4k_t<32, 64, 0, 0, omlx_gqmm::MxQT<bfloat>>) kernel_core_moe_routed_down_q4k_t<32, 64, 0, 0, omlx_gqmm::MxQT<bfloat>>;
template [[host_name("kernel_core_moe_routed_down_bf16_mx_64")]] [[kernel]] decltype(kernel_core_moe_routed_down_q4k_t<64, 64, 0, 0, omlx_gqmm::MxQT<bfloat>>) kernel_core_moe_routed_down_q4k_t<64, 64, 0, 0, omlx_gqmm::MxQT<bfloat>>;
template [[host_name("kernel_core_moe_routed_down_bf16_mx_128")]] [[kernel]] decltype(kernel_core_moe_routed_down_q4k_t<128, 128, 32, 8192, omlx_gqmm::MxQT<bfloat>>) kernel_core_moe_routed_down_q4k_t<128, 128, 32, 8192, omlx_gqmm::MxQT<bfloat>>;
template [[host_name("kernel_core_moe_routed_down_q6k_32")]] [[kernel]] decltype(kernel_core_moe_routed_down_q4k_t<32, 64, 0, 0, omlx_gqmm::Q6KQT<half>>) kernel_core_moe_routed_down_q4k_t<32, 64, 0, 0, omlx_gqmm::Q6KQT<half>>;
template [[host_name("kernel_core_moe_routed_down_q6k_64")]] [[kernel]] decltype(kernel_core_moe_routed_down_q4k_t<64, 64, 0, 0, omlx_gqmm::Q6KQT<half>>) kernel_core_moe_routed_down_q4k_t<64, 64, 0, 0, omlx_gqmm::Q6KQT<half>>;
template [[host_name("kernel_core_moe_routed_down_q6k_128")]] [[kernel]] decltype(kernel_core_moe_routed_down_q4k_t<128, 128, 32, 8192, omlx_gqmm::Q6KQT<half>>) kernel_core_moe_routed_down_q4k_t<128, 128, 32, 8192, omlx_gqmm::Q6KQT<half>>;

template <int BM, int BK, int GX, int PAD, typename QT = omlx_gqmm::Q4KQ>
[[kernel]] void kernel_core_moe_routed_down_wbf16_t(
        constant ds4_routed_args &a [[buffer(0)]],
        const device uint8_t *down_base [[buffer(1)]],
        const device int32_t *lists [[buffer(2)]],
        const device int32_t *counts [[buffer(3)]],
        const device typename QT::WT *mids [[buffer(4)]],
        device float *part [[buffer(5)]],
        const device uint32_t *offs [[buffer(6)]],
        const device uint32_t *tiles [[buffer(7)]],
        const device uint32_t *tile_count [[buffer(8)]],
        const device float *weights [[buffer(9)]],
        uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
        uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
        uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {
    using Q = QT;
    using T = typename Q::WT;
    using G = omlx_gqmm::Geo<BM, BK>;
    constexpr int BKP = BK + 16 / sizeof(T);
    threadgroup T Ws[omlx_gqmm::kBN * BKP + PAD / sizeof(T)];
    uint4 desc;
    int y_col;
    if (!omlx_gqmm::tile_of<GX>(tiles, tile_count[0], threadgroup_position_in_grid, int(a.out_rows), desc, y_col)) {
        return;
    }
    const uint e = desc.y;
    const device uint8_t *w = down_base + uint64_t(e - a.expert_first) * a.expert_bytes;
    Q q{};
    omlx_gqmm::routed_seg<T, Q, G, true, true, 0, false, true>(
        mids, (const device uint32_t *)nullptr, w, q, uint4(desc.x, 0u, desc.z, 0u), y_col, (device T *)part,
        int(a.out_rows), int(a.in_dim), Ws, simdgroup_index_in_threadgroup, thread_index_in_simdgroup, T(0),
        lists + uint64_t(e) * a.list_cap + desc.w, part, a.n_slots, a.n_out,
        (device half *)nullptr, 0.0f, weights);
}
template [[host_name("kernel_core_moe_routed_down_wbf16_q4k_32")]] [[kernel]] decltype(kernel_core_moe_routed_down_wbf16_t<32, 64, 0, 0>) kernel_core_moe_routed_down_wbf16_t<32, 64, 0, 0>;
template [[host_name("kernel_core_moe_routed_down_wbf16_q4k_64")]] [[kernel]] decltype(kernel_core_moe_routed_down_wbf16_t<64, 64, 0, 0>) kernel_core_moe_routed_down_wbf16_t<64, 64, 0, 0>;
template [[host_name("kernel_core_moe_routed_down_wbf16_q4k_128")]] [[kernel]] decltype(kernel_core_moe_routed_down_wbf16_t<128, 128, 32, 8192>) kernel_core_moe_routed_down_wbf16_t<128, 128, 32, 8192>;
template [[host_name("kernel_core_moe_routed_down_wbf16_mx_32")]] [[kernel]] decltype(kernel_core_moe_routed_down_wbf16_t<32, 64, 0, 0, omlx_gqmm::MxQ>) kernel_core_moe_routed_down_wbf16_t<32, 64, 0, 0, omlx_gqmm::MxQ>;
template [[host_name("kernel_core_moe_routed_down_wbf16_mx_64")]] [[kernel]] decltype(kernel_core_moe_routed_down_wbf16_t<64, 64, 0, 0, omlx_gqmm::MxQ>) kernel_core_moe_routed_down_wbf16_t<64, 64, 0, 0, omlx_gqmm::MxQ>;
template [[host_name("kernel_core_moe_routed_down_wbf16_mx_128")]] [[kernel]] decltype(kernel_core_moe_routed_down_wbf16_t<128, 128, 32, 8192, omlx_gqmm::MxQ>) kernel_core_moe_routed_down_wbf16_t<128, 128, 32, 8192, omlx_gqmm::MxQ>;
template [[host_name("kernel_core_moe_routed_down_wbf16_iq2_32")]] [[kernel]] decltype(kernel_core_moe_routed_down_wbf16_t<32, 64, 0, 0, omlx_gqmm::IQ2QT<half>>) kernel_core_moe_routed_down_wbf16_t<32, 64, 0, 0, omlx_gqmm::IQ2QT<half>>;
template [[host_name("kernel_core_moe_routed_down_wbf16_iq2_64")]] [[kernel]] decltype(kernel_core_moe_routed_down_wbf16_t<64, 64, 0, 0, omlx_gqmm::IQ2QT<half>>) kernel_core_moe_routed_down_wbf16_t<64, 64, 0, 0, omlx_gqmm::IQ2QT<half>>;
template [[host_name("kernel_core_moe_routed_down_wbf16_iq2_128")]] [[kernel]] decltype(kernel_core_moe_routed_down_wbf16_t<128, 128, 32, 8192, omlx_gqmm::IQ2QT<half>>) kernel_core_moe_routed_down_wbf16_t<128, 128, 32, 8192, omlx_gqmm::IQ2QT<half>>;
template [[host_name("kernel_core_moe_routed_down_wbf16_q2k_32")]] [[kernel]] decltype(kernel_core_moe_routed_down_wbf16_t<32, 64, 0, 0, omlx_gqmm::Q2KQT<half>>) kernel_core_moe_routed_down_wbf16_t<32, 64, 0, 0, omlx_gqmm::Q2KQT<half>>;
template [[host_name("kernel_core_moe_routed_down_wbf16_q2k_64")]] [[kernel]] decltype(kernel_core_moe_routed_down_wbf16_t<64, 64, 0, 0, omlx_gqmm::Q2KQT<half>>) kernel_core_moe_routed_down_wbf16_t<64, 64, 0, 0, omlx_gqmm::Q2KQT<half>>;
template [[host_name("kernel_core_moe_routed_down_wbf16_q2k_128")]] [[kernel]] decltype(kernel_core_moe_routed_down_wbf16_t<128, 128, 32, 8192, omlx_gqmm::Q2KQT<half>>) kernel_core_moe_routed_down_wbf16_t<128, 128, 32, 8192, omlx_gqmm::Q2KQT<half>>;
template [[host_name("kernel_core_moe_routed_down_wbf16_q6k_32")]] [[kernel]] decltype(kernel_core_moe_routed_down_wbf16_t<32, 64, 0, 0, omlx_gqmm::Q6KQT<half>>) kernel_core_moe_routed_down_wbf16_t<32, 64, 0, 0, omlx_gqmm::Q6KQT<half>>;
template [[host_name("kernel_core_moe_routed_down_wbf16_q6k_64")]] [[kernel]] decltype(kernel_core_moe_routed_down_wbf16_t<64, 64, 0, 0, omlx_gqmm::Q6KQT<half>>) kernel_core_moe_routed_down_wbf16_t<64, 64, 0, 0, omlx_gqmm::Q6KQT<half>>;
template [[host_name("kernel_core_moe_routed_down_wbf16_q6k_128")]] [[kernel]] decltype(kernel_core_moe_routed_down_wbf16_t<128, 128, 32, 8192, omlx_gqmm::Q6KQT<half>>) kernel_core_moe_routed_down_wbf16_t<128, 128, 32, 8192, omlx_gqmm::Q6KQT<half>>;

template <int BM, int BK, int GX, int PAD, typename QT>
[[kernel]] void kernel_core_moe_routed_up_relu2_t(
        constant ds4_routed_args &a [[buffer(0)]],
        const device uint8_t *up_base [[buffer(1)]],
        const device int32_t *counts [[buffer(2)]],
        const device bfloat *xs [[buffer(3)]],
        device bfloat *mids [[buffer(4)]],
        const device uint32_t *offs [[buffer(5)]],
        const device uint32_t *tiles [[buffer(6)]],
        const device uint32_t *tile_count [[buffer(7)]],
        uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
        uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
        uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {
    using Q = QT;
    using G = omlx_gqmm::Geo<BM, BK>;
    constexpr int BKP = BK + 16 / sizeof(bfloat);
    threadgroup bfloat Ws[omlx_gqmm::kBN * BKP + PAD / sizeof(bfloat)];
    uint4 desc;
    int y_col;
    if (!omlx_gqmm::tile_of<GX>(tiles, tile_count[0], threadgroup_position_in_grid, int(a.out_rows), desc, y_col)) {
        return;
    }
    const uint e = desc.y;
    const device uint8_t *w = up_base + uint64_t(e - a.expert_first) * a.expert_bytes;
    Q q{};
    omlx_gqmm::routed_seg<bfloat, Q, G, true, true, 3>(
        xs, (const device uint32_t *)nullptr, w, q, uint4(desc.x, 0u, desc.z, 0u), y_col, mids,
        int(a.out_rows), int(a.in_dim), Ws, simdgroup_index_in_threadgroup, thread_index_in_simdgroup, bfloat(a.clamp_scale),
        (const device int32_t *)nullptr, (device float *)nullptr, a.n_slots, a.n_out);
}
template [[host_name("kernel_core_moe_routed_up_relu2_iq2_32")]] [[kernel]] decltype(kernel_core_moe_routed_up_relu2_t<32, 64, 0, 0, omlx_gqmm::IQ2QT<bfloat>>) kernel_core_moe_routed_up_relu2_t<32, 64, 0, 0, omlx_gqmm::IQ2QT<bfloat>>;
template [[host_name("kernel_core_moe_routed_up_relu2_iq2_64")]] [[kernel]] decltype(kernel_core_moe_routed_up_relu2_t<64, 64, 0, 0, omlx_gqmm::IQ2QT<bfloat>>) kernel_core_moe_routed_up_relu2_t<64, 64, 0, 0, omlx_gqmm::IQ2QT<bfloat>>;
template [[host_name("kernel_core_moe_routed_up_relu2_iq2_128")]] [[kernel]] decltype(kernel_core_moe_routed_up_relu2_t<128, 128, 32, 8192, omlx_gqmm::IQ2QT<bfloat>>) kernel_core_moe_routed_up_relu2_t<128, 128, 32, 8192, omlx_gqmm::IQ2QT<bfloat>>;
template [[host_name("kernel_core_moe_routed_up_relu2_q2k_32")]] [[kernel]] decltype(kernel_core_moe_routed_up_relu2_t<32, 64, 0, 0, omlx_gqmm::Q2KQT<bfloat>>) kernel_core_moe_routed_up_relu2_t<32, 64, 0, 0, omlx_gqmm::Q2KQT<bfloat>>;
template [[host_name("kernel_core_moe_routed_up_relu2_q2k_64")]] [[kernel]] decltype(kernel_core_moe_routed_up_relu2_t<64, 64, 0, 0, omlx_gqmm::Q2KQT<bfloat>>) kernel_core_moe_routed_up_relu2_t<64, 64, 0, 0, omlx_gqmm::Q2KQT<bfloat>>;
template [[host_name("kernel_core_moe_routed_up_relu2_q2k_128")]] [[kernel]] decltype(kernel_core_moe_routed_up_relu2_t<128, 128, 32, 8192, omlx_gqmm::Q2KQT<bfloat>>) kernel_core_moe_routed_up_relu2_t<128, 128, 32, 8192, omlx_gqmm::Q2KQT<bfloat>>;
template [[host_name("kernel_core_moe_routed_up_relu2_mx_32")]] [[kernel]] decltype(kernel_core_moe_routed_up_relu2_t<32, 64, 0, 0, omlx_gqmm::MxQT<bfloat>>) kernel_core_moe_routed_up_relu2_t<32, 64, 0, 0, omlx_gqmm::MxQT<bfloat>>;
template [[host_name("kernel_core_moe_routed_up_relu2_mx_64")]] [[kernel]] decltype(kernel_core_moe_routed_up_relu2_t<64, 64, 0, 0, omlx_gqmm::MxQT<bfloat>>) kernel_core_moe_routed_up_relu2_t<64, 64, 0, 0, omlx_gqmm::MxQT<bfloat>>;
template [[host_name("kernel_core_moe_routed_up_relu2_mx_128")]] [[kernel]] decltype(kernel_core_moe_routed_up_relu2_t<128, 128, 32, 8192, omlx_gqmm::MxQT<bfloat>>) kernel_core_moe_routed_up_relu2_t<128, 128, 32, 8192, omlx_gqmm::MxQT<bfloat>>;

template <int BM, int BK, int GX, int PAD, bool ALL, typename QT = omlx_gqmm::Q4KQ>
[[kernel]] void kernel_core_moe_routed_mid_q4k_t(
        constant ds4_routed_args &a [[buffer(0)]],
        const device uint8_t *gate_base [[buffer(1)]],
        const device uint8_t *up_base [[buffer(2)]],
        const device int32_t *lists [[buffer(3)]],
        const device int32_t *counts [[buffer(4)]],
        const device half *xs [[buffer(5)]],
        device float *mid [[buffer(6)]],
        device half *midh [[buffer(7)]],
        const device uint32_t *offs [[buffer(8)]],
        device half *mids [[buffer(9)]],
        const device uint32_t *tiles [[buffer(10)]],
        const device uint32_t *tile_count [[buffer(11)]],
        uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
        uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
        uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {
    using Q = QT;
    using G = omlx_gqmm::Geo<BM, BK>;
    constexpr int BKP = BK + 16 / sizeof(half);
    threadgroup half Ws[omlx_gqmm::kBN * BKP + PAD / sizeof(half)];
    uint4 desc;
    int y_col;
    const int N = int(2u * a.out_rows);
    if (!omlx_gqmm::tile_of<GX>(tiles, tile_count[0], threadgroup_position_in_grid, N, desc, y_col)) {
        return;
    }
    const uint e = desc.y;
    Q q{};
    q.up = up_base + uint64_t(e - a.expert_first) * a.expert_bytes;
    const device uint8_t *w = gate_base + uint64_t(e - a.expert_first) * a.expert_bytes;
    omlx_gqmm::routed_seg<half, Q, G, true, true, 2>(
        xs, (const device uint32_t *)nullptr, w, q, uint4(desc.x, 0u, desc.z, 0u), y_col, mids,
        N, int(a.in_dim), Ws, simdgroup_index_in_threadgroup, thread_index_in_simdgroup, half(0),
        lists + uint64_t(e) * a.list_cap + desc.w, mid, a.n_slots, a.n_out, ALL ? midh : (device half *)nullptr,
        as_type<float>(a.pad));
}
template [[host_name("kernel_core_moe_routed_mid_q4k_32")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<32, 64, 0, 0, false>) kernel_core_moe_routed_mid_q4k_t<32, 64, 0, 0, false>;
template [[host_name("kernel_core_moe_routed_mid_q4k_64")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<64, 64, 0, 0, false>) kernel_core_moe_routed_mid_q4k_t<64, 64, 0, 0, false>;
template [[host_name("kernel_core_moe_routed_mid_q4k_128")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<128, 128, 32, 8192, false>) kernel_core_moe_routed_mid_q4k_t<128, 128, 32, 8192, false>;
template [[host_name("kernel_core_moe_routed_mid_q4k_32_all")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<32, 64, 0, 0, true>) kernel_core_moe_routed_mid_q4k_t<32, 64, 0, 0, true>;
template [[host_name("kernel_core_moe_routed_mid_q4k_64_all")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<64, 64, 0, 0, true>) kernel_core_moe_routed_mid_q4k_t<64, 64, 0, 0, true>;
template [[host_name("kernel_core_moe_routed_mid_q4k_128_all")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<128, 128, 32, 8192, true>) kernel_core_moe_routed_mid_q4k_t<128, 128, 32, 8192, true>;
template [[host_name("kernel_core_moe_routed_mid_iq2_32")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<32, 64, 0, 0, false, omlx_gqmm::IQ2QT<half>>) kernel_core_moe_routed_mid_q4k_t<32, 64, 0, 0, false, omlx_gqmm::IQ2QT<half>>;
template [[host_name("kernel_core_moe_routed_mid_iq2_64")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<64, 64, 0, 0, false, omlx_gqmm::IQ2QT<half>>) kernel_core_moe_routed_mid_q4k_t<64, 64, 0, 0, false, omlx_gqmm::IQ2QT<half>>;
template [[host_name("kernel_core_moe_routed_mid_iq2_128")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<128, 128, 32, 8192, false, omlx_gqmm::IQ2QT<half>>) kernel_core_moe_routed_mid_q4k_t<128, 128, 32, 8192, false, omlx_gqmm::IQ2QT<half>>;
template [[host_name("kernel_core_moe_routed_mid_iq2_32_all")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<32, 64, 0, 0, true, omlx_gqmm::IQ2QT<half>>) kernel_core_moe_routed_mid_q4k_t<32, 64, 0, 0, true, omlx_gqmm::IQ2QT<half>>;
template [[host_name("kernel_core_moe_routed_mid_iq2_64_all")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<64, 64, 0, 0, true, omlx_gqmm::IQ2QT<half>>) kernel_core_moe_routed_mid_q4k_t<64, 64, 0, 0, true, omlx_gqmm::IQ2QT<half>>;
template [[host_name("kernel_core_moe_routed_mid_iq2_128_all")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<128, 128, 32, 8192, true, omlx_gqmm::IQ2QT<half>>) kernel_core_moe_routed_mid_q4k_t<128, 128, 32, 8192, true, omlx_gqmm::IQ2QT<half>>;
template [[host_name("kernel_core_moe_routed_mid_q2k_32")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<32, 64, 0, 0, false, omlx_gqmm::Q2KQT<half>>) kernel_core_moe_routed_mid_q4k_t<32, 64, 0, 0, false, omlx_gqmm::Q2KQT<half>>;
template [[host_name("kernel_core_moe_routed_mid_q2k_64")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<64, 64, 0, 0, false, omlx_gqmm::Q2KQT<half>>) kernel_core_moe_routed_mid_q4k_t<64, 64, 0, 0, false, omlx_gqmm::Q2KQT<half>>;
template [[host_name("kernel_core_moe_routed_mid_q2k_128")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<128, 128, 32, 8192, false, omlx_gqmm::Q2KQT<half>>) kernel_core_moe_routed_mid_q4k_t<128, 128, 32, 8192, false, omlx_gqmm::Q2KQT<half>>;
template [[host_name("kernel_core_moe_routed_mid_q2k_32_all")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<32, 64, 0, 0, true, omlx_gqmm::Q2KQT<half>>) kernel_core_moe_routed_mid_q4k_t<32, 64, 0, 0, true, omlx_gqmm::Q2KQT<half>>;
template [[host_name("kernel_core_moe_routed_mid_q2k_64_all")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<64, 64, 0, 0, true, omlx_gqmm::Q2KQT<half>>) kernel_core_moe_routed_mid_q4k_t<64, 64, 0, 0, true, omlx_gqmm::Q2KQT<half>>;
template [[host_name("kernel_core_moe_routed_mid_q2k_128_all")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<128, 128, 32, 8192, true, omlx_gqmm::Q2KQT<half>>) kernel_core_moe_routed_mid_q4k_t<128, 128, 32, 8192, true, omlx_gqmm::Q2KQT<half>>;
template [[host_name("kernel_core_moe_routed_mid_mx_32")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<32, 64, 0, 0, false, omlx_gqmm::MxQ>) kernel_core_moe_routed_mid_q4k_t<32, 64, 0, 0, false, omlx_gqmm::MxQ>;
template [[host_name("kernel_core_moe_routed_mid_mx_64")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<64, 64, 0, 0, false, omlx_gqmm::MxQ>) kernel_core_moe_routed_mid_q4k_t<64, 64, 0, 0, false, omlx_gqmm::MxQ>;
template [[host_name("kernel_core_moe_routed_mid_mx_128")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<128, 128, 32, 8192, false, omlx_gqmm::MxQ>) kernel_core_moe_routed_mid_q4k_t<128, 128, 32, 8192, false, omlx_gqmm::MxQ>;
template [[host_name("kernel_core_moe_routed_mid_mx_32_all")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<32, 64, 0, 0, true, omlx_gqmm::MxQ>) kernel_core_moe_routed_mid_q4k_t<32, 64, 0, 0, true, omlx_gqmm::MxQ>;
template [[host_name("kernel_core_moe_routed_mid_mx_64_all")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<64, 64, 0, 0, true, omlx_gqmm::MxQ>) kernel_core_moe_routed_mid_q4k_t<64, 64, 0, 0, true, omlx_gqmm::MxQ>;
template [[host_name("kernel_core_moe_routed_mid_mx_128_all")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<128, 128, 32, 8192, true, omlx_gqmm::MxQ>) kernel_core_moe_routed_mid_q4k_t<128, 128, 32, 8192, true, omlx_gqmm::MxQ>;
template [[host_name("kernel_core_moe_routed_mid_q6k_32")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<32, 64, 0, 0, false, omlx_gqmm::Q6KQT<half>>) kernel_core_moe_routed_mid_q4k_t<32, 64, 0, 0, false, omlx_gqmm::Q6KQT<half>>;
template [[host_name("kernel_core_moe_routed_mid_q6k_64")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<64, 64, 0, 0, false, omlx_gqmm::Q6KQT<half>>) kernel_core_moe_routed_mid_q4k_t<64, 64, 0, 0, false, omlx_gqmm::Q6KQT<half>>;
template [[host_name("kernel_core_moe_routed_mid_q6k_128")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<128, 128, 32, 8192, false, omlx_gqmm::Q6KQT<half>>) kernel_core_moe_routed_mid_q4k_t<128, 128, 32, 8192, false, omlx_gqmm::Q6KQT<half>>;
template [[host_name("kernel_core_moe_routed_mid_q6k_32_all")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<32, 64, 0, 0, true, omlx_gqmm::Q6KQT<half>>) kernel_core_moe_routed_mid_q4k_t<32, 64, 0, 0, true, omlx_gqmm::Q6KQT<half>>;
template [[host_name("kernel_core_moe_routed_mid_q6k_64_all")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<64, 64, 0, 0, true, omlx_gqmm::Q6KQT<half>>) kernel_core_moe_routed_mid_q4k_t<64, 64, 0, 0, true, omlx_gqmm::Q6KQT<half>>;
template [[host_name("kernel_core_moe_routed_mid_q6k_128_all")]] [[kernel]] decltype(kernel_core_moe_routed_mid_q4k_t<128, 128, 32, 8192, true, omlx_gqmm::Q6KQT<half>>) kernel_core_moe_routed_mid_q4k_t<128, 128, 32, 8192, true, omlx_gqmm::Q6KQT<half>>;
