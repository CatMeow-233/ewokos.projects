# kernels.geom - stable kernels the launch hook knows (the slot registry of
# llm/experimental/engine/llm_hook.inc; test_hook checks that the two agree).
#
# One kernel per line: <name> <abi> <geom>
#   abi   one letter per kernel parameter, in order: p pointer, i int, f float
#         (as the engine passes them; must match the sim descriptor sizes)
#   geom  regrid    an adapter may change grid and block
#         regrid1d  the same while gridDim.y == 1; 2-D launches keep theirs
#                   (q6k_gemvr's split-K path, gridDim.y = ks)
#         fixed     parameters may change, geometry may not: the kernel splits
#                   its blocks statically and needs all warps resident
# Kernels that are not listed here are never re-gridded and cannot be
# substituted.
q4k_gemvr                  pppii             regrid
q6k_gemvr                  pppii             regrid1d
q4k_gemv3r                 ppippippipi       regrid
q6k_gemv3r                 ppippippipi       regrid
q4q6k_gemv3r               ppippippipi       fixed
q4k_gemv3r_rope            ppippippipipi     regrid
q4q6k_gemv3r_rope_an       ppippippippppifpi fixed
q4q6k_gemv3r_rope_an_2560  ppippippippppifpi fixed
q4k_ffn_an                 pppippppif        fixed
q4k_ffn_an_2560            pppippppif        fixed
attention_decode_gqa3      ppppiiiiif        regrid
attention_decode_gqa3_hd64 ppppiiiiif        regrid
attention_decode_gqa2      ppppiiiiif        regrid
attention_decode_gqa2w     ppppiiiiif        regrid
argmax_f32                 pip               regrid
q4k_gemm                   pppiii            regrid
q6k_gemm                   pppiii            regrid
