# Third-party code

Jucee is licensed under the Apache License 2.0 ([`LICENSE`](LICENSE), with the copyright in
[`NOTICE`](NOTICE)). The engine in `engine/` keeps the MIT terms and copyright holders
it came with ([`engine/LICENSE`](engine/LICENSE)). The code and assets below came from other projects and
keep their own terms. The app carries this file and the standalone license texts it names in
`Contents/Resources/licenses/`.

## OMP v19.0.1 -- `Resources/omp/omp`

The coding-session executable is the unmodified Apple Silicon release from
https://github.com/can1357/oh-my-pi/releases/tag/v19.0.1. It is MIT licensed;
its complete license ships as `Resources/licenses/OMP-LICENSE`.

## SwiftTerm v1.11.2

Jucee uses the MIT-licensed [SwiftTerm](https://github.com/migueldeicaza/SwiftTerm)
library for its macOS terminal view. Its license ships as
`Resources/licenses/SwiftTerm-LICENSE`.

## oMLX 0.7.1.dev2 -- `engine/core/core_moe_routed.metal`

Copyright 2025 oMLX contributors. Licensed under the Apache License 2.0, whose full text is
[`LICENSE`](LICENSE) (and [`engine/licenses/Apache-2.0.txt`](engine/licenses/Apache-2.0.txt)). oMLX
publishes no NOTICE file.

The routed experts' down tiles are ported from oMLX's `omlx/patches/m5_gather_qmm_nax.py`
(https://github.com/jundot/omlx): the tile pre-pass, `gather_seg`, `TileLoader` and `Geo`, as MLX
generated the Metal source for them. The header of `core_moe_routed.metal` carries the attribution
and lists what was changed.

## MLX -- `engine/core/core_moe_routed.metal`

The same file inlines MLX's Metal headers as MLX compiled them (`steel/gemm/nax.h`, `utils.h`,
`bf16.h`, `fp4.h`, `fp8.h`; https://github.com/ml-explore/mlx), under this license:

```
MIT License

Copyright © 2023-2025 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Rax -- `engine/rax.c`, `engine/rax.h`, `engine/rax_malloc.h`

Radix tree implementation linked into `jucee-engine` (https://github.com/antirez/rax):

```
Copyright (c) 2017-2026, Salvatore Sanfilippo <antirez at gmail dot com>
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

  * Redistributions of source code must retain the above copyright notice,
    this list of conditions and the following disclaimer.
  * Redistributions in binary form must reproduce the above copyright
    notice, this list of conditions and the following disclaimer in the
    documentation and/or other materials provided with the distribution.
  * Neither the name of Redis nor the names of its contributors may be used
    to endorse or promote products derived from this software without
    specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

## linenoise -- `engine/linenoise.c`, `engine/linenoise.h`

Line editing library linked into `ds4` (https://github.com/antirez/linenoise):

```
Copyright (c) 2010-2023, Salvatore Sanfilippo <antirez at gmail dot com>
Copyright (c) 2010-2013, Pieter Noordhuis <pcnoordhuis at gmail dot com>
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

  * Redistributions of source code must retain the above copyright
    notice, this list of conditions and the following disclaimer.
  * Redistributions in binary form must reproduce the above copyright
    notice, this list of conditions and the following disclaimer in the
    documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## IRIS image decoders -- `engine/third_party/iris/`

PNG and JPEG image decoders (`jpeg.h`, `png.h`) compiled into `ds4` and `jucee-engine`.
Copyright (c) 2026 Salvatore Sanfilippo, MIT licensed; full license at
[`engine/third_party/iris/LICENSE`](engine/third_party/iris/LICENSE) and bundled as
`Resources/licenses/IRIS-LICENSE`.

## YaRN RoPE scaling -- `engine/core/core_rope.metal`

YaRN frequency scaling derived from https://github.com/jquesnelle/yarn:

```
MIT License

Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Fredoka -- `console/Fredoka.woff2`

The setup wizard's wordmark typeface, as Google Fonts serves its Latin subset (variable weight, WOFF2):
Fredoka (https://github.com/hafontia/Fredoka-One; Copyright 2016 The Fredoka Project Authors), licensed
under the SIL Open Font License, Version 1.1, whose full text ships beside the file
(`console/OFL-Fredoka.txt`) and in `Resources/licenses/OFL-Fredoka.txt`.

## Benchmark corpora and question sets -- `bench/`

The built-in Benchmark screen bundles evaluation datasets and prompt corpora in
`Resources/bench/`, documented in full in [`bench/ATTRIBUTION.md`](bench/ATTRIBUTION.md):

- **CPython v3.13.0 standard library** (`bench/code.txt`): 39 unmodified modules concatenated into
  one code prompt file, under the Python Software Foundation License Version 2
  ([`bench/code-LICENSE.txt`](bench/code-LICENSE.txt) and `Resources/licenses/CPython-PSF-LICENSE`).
- **Moby-Dick** (`bench/corpus.txt`): Herman Melville, Project Gutenberg eBook #2701 (public domain
  in the United States).
- **Question sets** (`bench/data/`): MMLU (MIT), GSM8K (MIT), HellaSwag (MIT), TruthfulQA
  (Apache 2.0), WinoGrande (CC-BY / Apache 2.0), and ARC-Challenge (CC-BY-SA-4.0,
  https://creativecommons.org/licenses/by-sa/4.0/ — `bench/data/arc.jsonl` remains under
  CC-BY-SA-4.0, with prompts formatted and ordered by `bench/make-data.py`).
