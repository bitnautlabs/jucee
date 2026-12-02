# Progressive JPEG AC-refinement ZRL fixtures

These images exercise successive-approximation AC refinement (`Ss=1, Se=63,
Ah=2, Al=1`) with restart markers. The unpatched Iris decoder mishandles ZRL
(`run=15, size=0`) in that scan: it keeps consuming correction bits after the
16th currently-zero coefficient.

Generated with libjpeg-turbo 3.2.0 `cjpeg`. Re-run `./generate.sh` if you have
`cjpeg` on `PATH`.

| File | Size | Why it is here |
| --- | --- | --- |
| `prog_ac_refine_zrl_gray.jpg` | 24x16 grayscale | Unpatched decode succeeds but pixels differ from libjpeg-turbo. Patched decode is bit-exact with `djpeg`. |
| `prog_ac_refine_zrl_420.jpg` | 64x48 YCbCr 4:2:0 | Unpatched `jpeg_load` returns NULL. Patched decode is bit-exact with `djpeg`. |
| `prog_sos_se_oob.jpg` | 1x1 grayscale, 120 bytes | A progressive AC scan with `Se=200` (antirez/ds4 issue 1292). Without the SOS checks the AC decoder indexes its 64-entry zigzag table past 63 and writes outside the coefficient block; with them the file is refused. Not made by `cjpeg`: the bytes are the issue's reproducer. |

`make test` decodes the first two and refuses the third through
`tests/test_image_decode`, which also refuses a DC scan with `Se != 0`.
