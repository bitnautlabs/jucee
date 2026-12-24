#!/usr/bin/env python3
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gguf-tools" / "tests"))
import gguf_fixture as fx  # noqa: E402

Q2 = "DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf"
VISION = "DeepSeek-V4.1-Flash-1214-Vision.gguf"
DS41_DFLY2 = "DeepSeek-V4.1-Flash-DFly2-MXFP4-AttnQ8.gguf"
GLM53_Q2 = "GLM-5.3-Flash-Q2.gguf"
GLM53_Q4 = "GLM-5.3-Flash-Q4_K-AttnQ8.gguf"
GLM53_FP8 = "GLM-5.3-Flash-FP8.gguf"
GLM53_VISION = "GLM-5.3-Flash-Vision-Encoder.gguf"
GLM53_DFLY2 = "GLM-5.3-Flash-DFly2-Q4_K.gguf"
QWEN_Q2 = "Qwen3.8-Flash-Next-Q2.gguf"
QWEN_Q4 = "Qwen3.8-Flash-Next-Q4.gguf"
QWEN_VISION = "mmproj-Qwen3.8-Flash-Next-Q8_0.gguf"
HY4_VISION = "mmproj-Hy4-flash-bf16.gguf"
ARTIFACTS = {
    QWEN_Q2: (147207127040, "b1b93fa69aca5f187b0fb813aca8f3ec1beb5cf8cf0bd38cf041b93e0b6ccac9"),
    QWEN_Q4: (177280286720, "680944460a8cbe93ba8b6d7b6107213ffb7e22320bd913000e563ca0a0f25a8a"),
    QWEN_VISION: (616703104, "b2e9b5e4a44c107f8867e67dbf09b607fd99ae33c1a97a60a6720aeb252a9dad"),
    GLM53_Q2: (96505816384, "e81fd6241c6e55a64e1e14e47a3eab61a173fa8d7e4b5c1d1848827119705b32"),
    GLM53_Q4: (186002597184, "5d4fbd9d633497e1de5557496081bb28c727e1f104353a27ca87d23c12646fce"),
    GLM53_FP8: (327209059584, "59275e79a5246835226230616b3865fb599c661f242c38316b1cf82869bd14c9"),
    GLM53_VISION: (1127280960, "ae23e14c6979e889051b2e4a39351abcdafb161e18e606fae4d8c40095a4bf3a"),
    HY4_VISION: (1044397440, "8c33a48ef57480abf4854126964058a2015b5da3b773b14c847c995cf8899bda"),
    Q2: (365713686528, "f311ee9443e845fc2d468fc3d8b5a0bbd26f3a584a1964577c94eecc643aab32"),
    VISION: (970555552, "b7d1c614d43b558406db57487271e3c821d0fa80fdd5ad519b5d07d69d23a53c"),
    DS41_DFLY2: (8089815872, "f00d475c93a5f1ca9f9e7df647c3c2d01e3d2eb488296f31fa019c908972b499"),
    GLM53_DFLY2: (5875173568, "996cd15615e832e1bd2aa647e10c3369851a5b9d45bb6916904d7e8829686673"),
}
HY4_BASE = "Hy4-flash-Q4_K_M"
HY4 = HY4_BASE + ".gguf"
HY4_SHARDS = [f"{HY4_BASE}-{i:05d}-of-00002.gguf" for i in range(1, 3)]
HY4_Q8_BASE = "Hy4-flash-Q8_0"
HY4_Q8 = HY4_Q8_BASE + ".gguf"
HY4_Q8_SHARDS = [f"{HY4_Q8_BASE}-{i:05d}-of-00002.gguf" for i in range(1, 3)]
ARTIFACTS.update({
    HY4_SHARDS[0]: (104986517504, "d6f76e5620f949bb50b23d0104786a4d091c487b6bee331facbeb996445ebe14"),
    HY4_SHARDS[1]: (63360616128, "ecd6a0ecd7f258b1ee9211bf566261ae33efc1743ad40f58cb5004cf7b051839"),
    HY4_Q8_SHARDS[0]: (165498607232, "3877d75cf739dd9ae4b99850711ab0a67a600809f4f5a624495ae3df4a21c4de"),
    HY4_Q8_SHARDS[1]: (63360616128, "c3589e8789026f7de689a5bd2258daf018deddcbd903a443713051a6d84351a9"),
})
HY4_DFLY2 = "Hy4-flash-DFly2-Q8_0.gguf"
MUSE_DFLASH2 = "Muse-Spark-Open-DFlash2-Q8_0.gguf"
MUSE_VISION_REMOTE = "mmproj-Q8_0.gguf"
MUSE_VISION = "mmproj-Muse-Spark-Open-Q8_0.gguf"
ERGO_Q2_BASE = "Ergo-IQ2_XXS-Q2_K-DenseQ8"
ERGO_Q2 = ERGO_Q2_BASE + ".gguf"
ERGO_Q2_SHARDS = [f"{ERGO_Q2_BASE}-{i:05d}-of-00008.gguf" for i in range(1, 9)]
ERGO_FRESH_BASE = "Ergo-IQ2_XXS-MXFP4-DenseQ8"
ERGO_FRESH = ERGO_FRESH_BASE + ".gguf"
ERGO_FRESH_SHARDS = [f"{ERGO_FRESH_BASE}-{i:05d}-of-00010.gguf" for i in range(1, 11)]
ERGO_DSPARK = "Ergo-DSpark-Q8.gguf"
ERGO_MX_BASE = "Ergo-MXFP4"
ERGO_MX = ERGO_MX_BASE + ".gguf"
ERGO_MX_SHARDS = [f"{ERGO_MX_BASE}-{i:05d}-of-00015.gguf" for i in range(1, 16)]
ARTIFACTS.update({
    HY4_DFLY2: (898757760, "561f56fb1d4349be4f3eda8956597ad349314f09c9471267b24bc5ca9d1f9ff2"),
    MUSE_VISION_REMOTE: (2183868768, "c3a0613bb2be1dde38faec3d1d1bf2c118013626ab9623936de500a656232ed3"),
    MUSE_DFLASH2: (4756414848, "3c48c7cb13fed916f9276cb9564dbc53018d629c26e6241eee0d15b468b17d29"),
    ERGO_Q2_SHARDS[0]: (43599167488, "65bfb1a870b91304408230b3c69502251eac3b10a2f240e5179b009401f2a8d7"),
    ERGO_Q2_SHARDS[1]: (45298499584, "f10bd417df6cf932c7241ab5b25879ef94add351da48f0fb549bdbe372e230f8"),
    ERGO_Q2_SHARDS[2]: (45298499584, "b160078d3c83419caf54996d80c53a987ac69f5ee1b4d5235caa9d4f9a29f6f4"),
    ERGO_Q2_SHARDS[3]: (45298499584, "6b278517256cb1145260cb82fb02998f6c860f902eb0ed66e3ee40ce3472240b"),
    ERGO_Q2_SHARDS[4]: (45298499584, "639f338f9fb4eb6c88a01a98226e02b38e2ab315eb21888fc81bda8c637e8a90"),
    ERGO_Q2_SHARDS[5]: (45298499584, "07dba7595038695990068ddc554af447e32d17935471e395b6e1d50b36f82729"),
    ERGO_Q2_SHARDS[6]: (45298499584, "594995ece827061ae4a9b87dcb6d47f2ae00ddddd3972dee5893af79d3786ca2"),
    ERGO_Q2_SHARDS[7]: (35232169984, "0b12c9daa871792e5151da3bdae95b1ffd2d871675ba3a9c266db50088ff527b"),
    ERGO_FRESH_SHARDS[0]: (33532837888, "fa626b3c90f87307c21149fc74e69662521d5b2596566b6937bad13cce3a35bc"),
    ERGO_FRESH_SHARDS[1]: (47445983232, "252163410e428f8d15434141f0d939cba052a2b678b7500e3eb0fb33b1e9f30c"),
    ERGO_FRESH_SHARDS[2]: (47445983232, "1a6ad4d35e9f85ea63e4dd0a0c38abaac0e779ea6b31b1e073564af3e686a46b"),
    ERGO_FRESH_SHARDS[3]: (47445983232, "ba5317873832625867e1b9fe3c9939ec8b126f48ced149a20eab2c9012873adb"),
    ERGO_FRESH_SHARDS[4]: (47445983232, "8db69f3d59fc39dbeac662ebde7edda45c77cb0fa10fa2d1b6231e015d52375f"),
    ERGO_FRESH_SHARDS[5]: (47445983232, "d3adadc6ac6556c3405b9caf23c1094b12cc314d026de8de01349f43fa303844"),
    ERGO_FRESH_SHARDS[6]: (47445983232, "cae6c2c6a362cfbe4e19db74fa6301b612afa214a240804caa1d0c955186e36f"),
    ERGO_FRESH_SHARDS[7]: (47445983232, "2159c3d1739adb77fe52abf0edffb0c6bd5e0029379f8862d7ede52077881561"),
    ERGO_FRESH_SHARDS[8]: (47445983232, "e0c7d60728799031ad088bcdc5c400ee326d526bb8ed239ef47101cb5341ff98"),
    ERGO_FRESH_SHARDS[9]: (47445983232, "f1e007ef34202662e907cc0796e0f479c9bfc28f4a05705543e07b056453339c"),
    ERGO_DSPARK: (3566643808, "c4873ba87d13feb5145b7f487e9bd4371da17bd676c853656c70461c4d630619"),
    ERGO_MX_SHARDS[0]: (25941704704, "447e47caee342fd89c7b2b4f7be05be2a277da23abba3b8401b364c3038b9d9b"),
    ERGO_MX_SHARDS[1]: (25081380864, "6bf7868c7e331900642d08fbd8717ff4f6ed5f5365ebb27ed19a2722d566521d"),
    ERGO_MX_SHARDS[2]: (45634043904, "bb08affcc7ef7fa111e95f06aea99bb379edd57af21ad31770026486c69d9284"),
    ERGO_MX_SHARDS[3]: (45634043904, "be298b26cb8885f5a54bd82b473283d3120f96ee19152b65399775b967c889a1"),
    ERGO_MX_SHARDS[4]: (45634043904, "42f7b1e9f02a5622f79124980daad2915c43945f4c3f2c4494fcc744166f5f41"),
    ERGO_MX_SHARDS[5]: (45634043904, "25e15543b8da6da033eaf633198c548d8b21cf2481a3ec9c82315302a00217c5"),
    ERGO_MX_SHARDS[6]: (45634043904, "b4dd5e9e3b39f2900814e777bfe7a4de14e297872be20284f323d037d3cd7c4f"),
    ERGO_MX_SHARDS[7]: (45634043904, "0a0decedbacd80047c6066580a27ec5b2efe897d61b52f03bde0b7aa6f95e200"),
    ERGO_MX_SHARDS[8]: (45634043904, "e244f2fc349cf431a8089e8e654da3984f0b65e1948c0905490293b81b158024"),
    ERGO_MX_SHARDS[9]: (45634043904, "c81d89437569f0ee024c1603f9410a66a5b9693cd485890d241aea025cfa151f"),
    ERGO_MX_SHARDS[10]: (45634043904, "94e3a857903ba650918f36fdc00bfc8064209a52dd950f3ab5ab66f582681217"),
    ERGO_MX_SHARDS[11]: (45634043904, "6f0e0764e373e63df2ca9ef41138729323f16bb6661eeb439a346ccee52150e3"),
    ERGO_MX_SHARDS[12]: (45634043904, "6f001dd9c55ce019ddfafad5fb015c992c37ee4fbb27ec201046425ad63a9612"),
    ERGO_MX_SHARDS[13]: (45634043904, "34aa948630e36bf233c2aa3c280ff7ef9fd667a916e64ae656c4ed76c9a2a858"),
    ERGO_MX_SHARDS[14]: (27380432896, "0d40c988952dead2a7eb081ef006d61f12eee5e92263007636e81bc06b787b28"),
})
MISTRAL5_MX_BASE = "Mistral-5-Nano-95B-MXFP4"
MISTRAL5_MX = MISTRAL5_MX_BASE + ".gguf"
MISTRAL5_MX_SHARDS = [f"{MISTRAL5_MX_BASE}-{i:05d}-of-00002.gguf" for i in range(1, 3)]
ARTIFACTS.update({
    MISTRAL5_MX_SHARDS[0]: (27586723840, "7631e0abbde34251ec718583ab246bd4c7d9048dd5b2a1217c728593f913a29b"),
    MISTRAL5_MX_SHARDS[1]: (27589738496, "1822a75adc69de8ffdfc79f9ba71b0a619034566ca69ab554e1c1191f5f5fb06"),
})
MUSE_BASE = "Muse-Spark-Open-816B-A42B-UD-IQ2_XXS"
MUSE_REMOTE = "UD-IQ2_XXS/" + MUSE_BASE
MUSE = MUSE_BASE + ".gguf"
MUSE_SHARDS = [f"{MUSE_REMOTE}-{i:05d}-of-00006.gguf" for i in range(1, 7)]
ARTIFACTS.update({
    MUSE_SHARDS[0]: (13079896, "ae5088022bfeb5d38203e72e0bd84d160ad016c6d52a01ae5443775151d31ab3"),
    MUSE_SHARDS[1]: (49978142592, "c2a142d343174da9de1863c9cb0e0fac6822599a1386e22ee7f9918382eb2f4e"),
    MUSE_SHARDS[2]: (49982687168, "ed9aef6098f7a1a28ab7c06adbc9a7f828848297529e5c61bc144d10f4bc6b71"),
    MUSE_SHARDS[3]: (49416673632, "92dcd5cc651dc092b3e48a19ebdcbd3d6e5cba02cabf859e8c2e892fb6616e9c"),
    MUSE_SHARDS[4]: (49263704352, "a68a5629e50437c88da9a21b82313786aef712531bd3144799d055454614f6a7"),
    MUSE_SHARDS[5]: (26914281664, "d3de32896c0bafff1dd438389b5d488216d971cd31ebb811aa6d640857e7b42c"),
})
MUSE_MX_BASE = "Muse-Spark-Open-816B-A42B-MXFP4"
MUSE_MX_REMOTE = "MXFP4/" + MUSE_MX_BASE
MUSE_MX = MUSE_MX_BASE + ".gguf"
MUSE_MX_SHARDS = [f"{MUSE_MX_REMOTE}-{i:05d}-of-00010.gguf" for i in range(1, 11)]
ARTIFACTS.update({
    MUSE_MX_SHARDS[0]: (36548427776, "9b769e3385510240d3bbae46d2c21dba2c1acfeb8738cb1f5f70d4531168e903"),
    MUSE_MX_SHARDS[1]: (47915745280, "4050fb0d89fe6dbc7eae6963c5f487a8136ce17f1d334baf0b7b63e18f0fd123"),
    MUSE_MX_SHARDS[2]: (47915745280, "611c0ceac1b2a4a9dedd9cdcaa42c808ad743d5473ed68ba1c5ff1d0be161327"),
    MUSE_MX_SHARDS[3]: (47915745280, "ada12dec47a5c9feb8189f31a296767c3b5d5a25f2687f7ed8faca54b915986b"),
    MUSE_MX_SHARDS[4]: (47915745280, "b0cb0deb96e29a7ab7f0a7d3f94ddd1ddc6af96047ddc2332eadd91b793fc31c"),
    MUSE_MX_SHARDS[5]: (47915745280, "c6ae83e4d53600653d256fd796b1f460371cd5dde467a471b296facb2ca31aa0"),
    MUSE_MX_SHARDS[6]: (47915745280, "904a1ecaef52681810df4bc0b4b122240d2b04e449b360c7e80185b01dfa7f93"),
    MUSE_MX_SHARDS[7]: (47915745280, "fc5958103f255414f2b7df53d18099650fc3c2980cfc8213e68ba594834baa4f"),
    MUSE_MX_SHARDS[8]: (47915745280, "2bc5a01542b98140913d63c322b84e280cd70784117eb462279bae95d70e8aa2"),
    MUSE_MX_SHARDS[9]: (41070641152, "4717aa67f4c0fcf03a82a6bcdf5e5446397605031c1db403c0305cf42de94799"),
})

MX_BASE = "DeepSeek-V4.1-Flash-1214-MXFP4-experts"
MX = MX_BASE + ".gguf"
MX_SHARDS = [f"{MX_BASE}-{i:05d}-of-00009.gguf" for i in range(1, 10)]
ARTIFACTS.update({
    MX_SHARDS[0]: (41953345536, "13629e5caeca60461419b8fdb50462631a84550a1a904ffa5154d9f39beb9bbe"),
    MX_SHARDS[1]: (42012180480, "6c1ab492f0d5ea591616de5338fd7be93f7303a3d9336a37f6664fd6e3bdd1a2"),
    MX_SHARDS[2]: (42182344704, "51097ee017ff6359633b6bb1c8e2e4c487c0dfd91c6b0c6171cd5df99f9b10fe"),
    MX_SHARDS[3]: (42006937600, "1f559b71b4cc8873946bada94f16eb15cba9453e7ad4bbeaa1f838e92964e404"),
    MX_SHARDS[4]: (42012344320, "c788f1b6fb95e90cd04bdde95489e4f5330b30f7584cf7e33923c4ec2ac73ebf"),
    MX_SHARDS[5]: (44355551232, "f45fe5cbd1658bbbcbce9f9b18b2d2e1fded3bf8799539122d672aa1f072d806"),
    MX_SHARDS[6]: (44328435712, "8fc2626dadc824aa3810d6e32cf9f076054e0e76154540f44d167a82ecf0c096"),
    MX_SHARDS[7]: (101377654784, "a92ec835a74d3dcde7fe6f737ca629e824e01934fcbb0ecf5a8cd6d9cf676881"),
    MX_SHARDS[8]: (101380423680, "7b19e3b4c191ee5aa1d65a2ef3ad00224ae6aab05ec18c2f07fb19ee2370b3d4"),
})

Q8_BASE = "Muse-Spark-Open-816B-A42B-Q8_0"
Q8_DIR = Q8_BASE + "-split"
Q8_SHARDS = [f"{Q8_BASE}-{i:05d}-of-00010.gguf" for i in range(1, 11)]
IMATRIX = "imatrix_unsloth.gguf"
ARTIFACTS.update({
    Q8_SHARDS[0]: (13075817, "f5d73f5091cfc885efcf98c976a4e5b611ac401a47620f71b57624ff51d9c9f0"),
    Q8_SHARDS[1]: (98230657216, "a07475b341428f341edc1e12c0215806755f93970f16335a25082ad9b422bfb9"),
    Q8_SHARDS[2]: (97674219648, "26b1e7453dbe3a7096d9c5ef4e2706e85eb24f6c6553ad0bf2be4c3aa0f509da"),
    Q8_SHARDS[3]: (98064474912, "d50a9401d98942ea10219e8e03e0f08c3ecb2cce1f3aaa23c5cc6c5db4ea8297"),
    Q8_SHARDS[4]: (98039295264, "22532f74b32c43081b16bcc2ef65df03041a1574c183f7262e3e8a42f42dabc8"),
    Q8_SHARDS[5]: (99523447872, "702124c9dc6642c061533ad38ef3e078b4ffb3fbe4b078e62a45fc60fd6d5b7d"),
    Q8_SHARDS[6]: (99888285472, "a7e78d2e9e38dcf9d80915f7d6925b09d118026adba39ea4a1b491dac4988cee"),
    Q8_SHARDS[7]: (97987574816, "8ce1282f6fcd2ed99e6e2dc6c3c12efc645722bc28e6c5e00dca5ec263e7e40d"),
    Q8_SHARDS[8]: (97987148288, "22d2058a342277869f86f59fe359cd3c4886c03d99c96ed4d5fdbc55128e7504"),
    Q8_SHARDS[9]: (84240009568, "1f386c819dea90ec04056d9115edaa6f23bd756c7dd0bf002aabed6bce095208"),
    IMATRIX: (795674144, "b0cfec2311a7455f7411a328894eedc78b72d2595bbaadfae430e7850d72376e"),
})

_MUSE_DIR = tempfile.TemporaryDirectory()
_MUSE_PATHS, MUSE_TENSORS, _, _ = fx.muse_split(_MUSE_DIR.name, base=MUSE_BASE, data_shards=5)
_MUSE_MX_PATHS, _, _, _ = fx.muse_split(_MUSE_DIR.name, base=MUSE_MX_BASE, data_shards=9)
_Q8_PATHS, _, _, _ = fx.muse_split(_MUSE_DIR.name, base=Q8_BASE, data_shards=9)
_MX_KVS, _MX_SHAPE = fx.muse_kvs()
_MX_TENSORS = (fx.muse_outer_tensors(_MX_SHAPE)[:1]
               + [t for il in range(_MX_SHAPE["layers"]) for t in fx.muse_layer_tensors(il, _MX_SHAPE)]
               + fx.muse_outer_tensors(_MX_SHAPE)[1:])
_MX_CUTS = [round(i * len(_MX_TENSORS) / 8) for i in range(9)]
_MX_PATHS = fx.write_split(_MUSE_DIR.name, MX_BASE, _MX_KVS,
                           [_MX_TENSORS[_MX_CUTS[i]:_MX_CUTS[i + 1]] for i in range(8)])
assert len(_MX_PATHS) == 9
_ERGO_KVS = [("general.architecture", fx.STR, "ergo")]
_ERGO_TENSORS = [(f"blk.{i}.weight", [2], 0, f"ergo{i:02d}xx".encode()) for i in range(15)]
_ERGO_PATHS = []
for _i, _t in enumerate(_ERGO_TENSORS):
    _kvs = (_ERGO_KVS if _i == 0 else []) + [
        ("split.no", fx.U16, _i), ("split.count", fx.U16, 15), ("split.tensors.count", fx.I32, 15),
    ]
    _ERGO_PATHS.append(fx.write_gguf(str(Path(_MUSE_DIR.name) / ERGO_MX_SHARDS[_i]), _kvs, [_t]))
assert len(_ERGO_PATHS) == 15
_ERGO_FRESH_TENSORS = [(f"blk.{i}.weight", [2], 0, f"efrs{i:02d}yy".encode()) for i in range(10)]
_ERGO_FRESH_PATHS = []
for _i, _t in enumerate(_ERGO_FRESH_TENSORS):
    _kvs = (_ERGO_KVS if _i == 0 else []) + [
        ("split.no", fx.U16, _i), ("split.count", fx.U16, 10), ("split.tensors.count", fx.I32, 10),
    ]
    _ERGO_FRESH_PATHS.append(fx.write_gguf(str(Path(_MUSE_DIR.name) / ERGO_FRESH_SHARDS[_i]), _kvs, [_t]))
assert len(_ERGO_FRESH_PATHS) == 10
_ERGO_Q2_TENSORS = [(f"blk.{i}.weight", [2], 0, f"eq2_{i:02d}zz".encode()) for i in range(8)]
_ERGO_Q2_PATHS = []
for _i, _t in enumerate(_ERGO_Q2_TENSORS):
    _kvs = (_ERGO_KVS if _i == 0 else []) + [
        ("split.no", fx.U16, _i), ("split.count", fx.U16, 8), ("split.tensors.count", fx.I32, 8),
    ]
    _ERGO_Q2_PATHS.append(fx.write_gguf(str(Path(_MUSE_DIR.name) / ERGO_Q2_SHARDS[_i]), _kvs, [_t]))
assert len(_ERGO_Q2_PATHS) == 8
_HY4_Q4_PATHS = []
_HY4_Q8_PATHS = []
for _base, _dest in ((HY4_BASE, _HY4_Q4_PATHS), (HY4_Q8_BASE, _HY4_Q8_PATHS)):
    for _i, _data in enumerate((b"abcdefgh", b"ijklmnop")):
        _kvs = [("general.architecture", fx.STR, "hy4"), ("split.no", fx.U16, _i),
                ("split.count", fx.U16, 2), ("split.tensors.count", fx.I32, 2)]
        _dest.append(fx.write_gguf(str(Path(_MUSE_DIR.name) / f"{_base}-{_i + 1:05d}-of-00002.gguf"),
                                   _kvs, [(f"weight.{_i}", [2], 0, _data)]))


def payload(name):
    if name in ERGO_MX_SHARDS:
        return Path(_ERGO_PATHS[ERGO_MX_SHARDS.index(name)]).read_bytes()
    if name in ERGO_FRESH_SHARDS:
        return Path(_ERGO_FRESH_PATHS[ERGO_FRESH_SHARDS.index(name)]).read_bytes()
    if name in ERGO_Q2_SHARDS:
        return Path(_ERGO_Q2_PATHS[ERGO_Q2_SHARDS.index(name)]).read_bytes()
    if name in HY4_SHARDS:
        return Path(_HY4_Q4_PATHS[HY4_SHARDS.index(name)]).read_bytes()
    if name in HY4_Q8_SHARDS:
        return Path(_HY4_Q8_PATHS[HY4_Q8_SHARDS.index(name)]).read_bytes()
    if name in MX_SHARDS:
        return Path(_MX_PATHS[MX_SHARDS.index(name)]).read_bytes()
    if name in MUSE_SHARDS:
        return Path(_MUSE_PATHS[MUSE_SHARDS.index(name)]).read_bytes()
    if name in MUSE_MX_SHARDS:
        return Path(_MUSE_MX_PATHS[MUSE_MX_SHARDS.index(name)]).read_bytes()
    if name in Q8_SHARDS:
        return Path(_Q8_PATHS[Q8_SHARDS.index(name)]).read_bytes()
    return (name + "\n").encode()


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve() / "source tree"
        self.root.mkdir()
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.out = self.root / "gguf files"
        self.script = self.root / "download_model.sh"
        text = (ROOT / "download_model.sh").read_text()
        for name, (size, sha) in ARTIFACTS.items():
            data = payload(name)
            pair = f"expected_bytes={size}\n            expected_sha={sha}"
            self.assertIn(pair, text, name)
            text = text.replace(
                pair,
                f"expected_bytes={len(data)}\n            expected_sha={hashlib.sha256(data).hexdigest()}",
                1,
            )
        self.script.write_text(text)
        hf = self.bin / "hf"
        hf.write_text("""#!/usr/bin/env python3
import os
from pathlib import Path
import sys
args = sys.argv[1:]
if args == ['--version']:
    sys.exit(0)
assert args[0] == 'download'
assert '--token' not in args, args
if os.environ.get('HF_TOKEN_LOG'):
    Path(os.environ['HF_TOKEN_LOG']).write_text(os.environ.get('HF_TOKEN', ''))
assert args[1] == ('jucee/Qwen3.8-Flash-Next-GGUF' if args[2].startswith(('Qwen', 'mmproj-Qwen3.8-'))
                   else 'jucee/GLM-5.3-Flash-DFly2' if args[2].startswith('GLM-5.3-Flash-DFly2')
                   else 'antirez/glm-5.3-flash-gguf' if args[2] == 'GLM-5.3-Flash-FP8.gguf'
                   else 'jucee/GLM-5.3-Flash-GGUF' if args[2].startswith('GLM-5.3-Flash-')
                   else 'jucee/Hy4-flash-DFly2' if args[2] == 'Hy4-flash-DFly2-Q8_0.gguf'
                   else 'jucee/Hy4-flash-GGUF' if args[2].startswith(('Hy4-flash-', 'mmproj-Hy4-'))
                   else 'jucee/Muse-Spark-Open-DFlash2' if args[2] == 'Muse-Spark-Open-DFlash2-Q8_0.gguf'
                   else 'jucee/Muse-Spark-Open-GGUF' if args[2].startswith(('UD-IQ2_XXS/', 'MXFP4/')) or args[2] == 'mmproj-Q8_0.gguf'
                   else 'unsloth/Muse-Spark-Open-816B-A42B-GGUF' if args[2] == 'imatrix_unsloth.gguf'
                   else 'ggml-org/Muse-Spark-Open-816B-A42B-GGUF' if args[2].startswith('Muse-Spark-Open-816B-A42B-Q8_0')
                   else 'jucee/DeepSeek-V4.1-Flash-DFly2' if args[2] == 'DeepSeek-V4.1-Flash-DFly2-MXFP4-AttnQ8.gguf'
                   else 'jucee/Amazon-Ergo-DSpark' if args[2] == 'Ergo-DSpark-Q8.gguf'
                   else 'jucee/Amazon-Ergo-GGUF' if args[2].startswith('Ergo-')
                   else 'jucee/DeepSeek-V4.1-Flash-GGUF'), args
if os.environ.get('FAIL_DOWNLOAD'):
    sys.exit(7)
out = Path(args[args.index('--local-dir') + 1])
(out / args[2]).parent.mkdir(parents=True, exist_ok=True)
if args[2].startswith(('UD-IQ2_XXS/', 'MXFP4/', 'Muse-Spark-Open-816B-A42B-Q8_0', 'DeepSeek-V4.1-Flash-1214-MXFP4', 'Ergo-MXFP4-', 'Ergo-IQ2_XXS-MXFP4-DenseQ8-', 'Ergo-IQ2_XXS-Q2_K-DenseQ8-', 'Hy4-flash-Q4_K_M-', 'Hy4-flash-Q8_0-')):
    (out / args[2]).write_bytes((Path(os.environ['MUSE_REMOTE']) / Path(args[2]).name).read_bytes())
else:
    (out / args[2]).write_bytes((args[2] + '\\n').encode())
""")
        hf.chmod(0o755)
        fake_curl = self.bin / "curl"
        fake_curl.write_text("""#!/usr/bin/env python3
import os
from pathlib import Path
import sys
args = sys.argv[1:]
if args == ['--version']:
    sys.exit(0)
assert not any('Bearer' in a for a in args), f'token leaked in curl argv: {args}'
if os.environ.get('CURL_ARGS_LOG'):
    Path(os.environ['CURL_ARGS_LOG']).write_text(' '.join(args))
if '-K' in args:
    cfg = sys.stdin.read()
    if os.environ.get('CURL_TOKEN_LOG'):
        Path(os.environ['CURL_TOKEN_LOG']).write_text(cfg)
if os.environ.get('FAIL_CURL_RC'):
    sys.exit(int(os.environ['FAIL_CURL_RC']))
if os.environ.get('FAIL_DOWNLOAD') or os.environ.get('FAIL_CURL'):
    sys.exit(22)
out_path = Path(args[args.index('-o') + 1])
url = args[-1]
prefix = 'https://huggingface.co/'
assert url.startswith(prefix), url
rest = url[len(prefix):]
repo, file_path = rest.split('/resolve/main/', 1)
expected_repo = ('jucee/Qwen3.8-Flash-Next-GGUF' if file_path.startswith(('Qwen', 'mmproj-Qwen3.8-'))
                 else 'jucee/GLM-5.3-Flash-DFly2' if file_path.startswith('GLM-5.3-Flash-DFly2')
                 else 'antirez/glm-5.3-flash-gguf' if file_path == 'GLM-5.3-Flash-FP8.gguf'
                 else 'jucee/GLM-5.3-Flash-GGUF' if file_path.startswith('GLM-5.3-Flash-')
                 else 'jucee/Hy4-flash-DFly2' if file_path == 'Hy4-flash-DFly2-Q8_0.gguf'
                 else 'jucee/Hy4-flash-GGUF' if file_path.startswith(('Hy4-flash-', 'mmproj-Hy4-'))
                 else 'jucee/Muse-Spark-Open-DFlash2' if file_path == 'Muse-Spark-Open-DFlash2-Q8_0.gguf'
                 else 'jucee/Muse-Spark-Open-GGUF' if file_path.startswith(('UD-IQ2_XXS/', 'MXFP4/')) or file_path == 'mmproj-Q8_0.gguf'
                 else 'unsloth/Muse-Spark-Open-816B-A42B-GGUF' if file_path == 'imatrix_unsloth.gguf'
                 else 'ggml-org/Muse-Spark-Open-816B-A42B-GGUF' if file_path.startswith('Muse-Spark-Open-816B-A42B-Q8_0')
                 else 'jucee/DeepSeek-V4.1-Flash-DFly2' if file_path == 'DeepSeek-V4.1-Flash-DFly2-MXFP4-AttnQ8.gguf'
                 else 'jucee/Amazon-Ergo-DSpark' if file_path == 'Ergo-DSpark-Q8.gguf'
                 else 'jucee/Amazon-Ergo-GGUF' if file_path.startswith('Ergo-')
                 else 'jucee/DeepSeek-V4.1-Flash-GGUF')
assert repo == expected_repo, (repo, expected_repo, file_path)
if file_path.startswith(('UD-IQ2_XXS/', 'MXFP4/', 'Muse-Spark-Open-816B-A42B-Q8_0', 'DeepSeek-V4.1-Flash-1214-MXFP4', 'Ergo-MXFP4-', 'Ergo-IQ2_XXS-MXFP4-DenseQ8-', 'Ergo-IQ2_XXS-Q2_K-DenseQ8-', 'Hy4-flash-Q4_K_M-', 'Hy4-flash-Q8_0-')):
    data = (Path(os.environ['MUSE_REMOTE']) / Path(file_path).name).read_bytes()
else:
    data = (file_path + '\\n').encode()
out_path.parent.mkdir(parents=True, exist_ok=True)
if '-C' in args and out_path.exists():
    cur = out_path.read_bytes()
    assert len(cur) < len(data), f'would trigger HTTP 416: {len(cur)} vs {len(data)}'
    with out_path.open('ab') as f:
        f.write(data[len(cur):])
else:
    out_path.write_bytes(data)
""")
        fake_curl.chmod(0o755)
        self.joiner = ROOT / "jucee-gguf-join"
        if self.joiner.is_file():
            dst = self.root / "jucee-gguf-join"
            dst.write_bytes(self.joiner.read_bytes())
            dst.chmod(0o755)
        self.env = dict(os.environ, HOME=str(self.root / "home"), HF_TOKEN="",
                        HF_HOME=str(self.root / "hf home"), HF_HUB_OFFLINE="1",
                        PATH=str(self.bin) + os.pathsep + os.environ["PATH"],
                        DS4_HF_CMD=str(hf), DS4_CURL_CMD=str(fake_curl),
                        DS4_GGUF_DIR=str(self.out), MUSE_REMOTE=_MUSE_DIR.name)
        tools = self.root / "gguf-tools"
        tools.mkdir()
        for name in ("gguf_join_split.py", "muse_spark_validate_gguf.py", "gguf_header.py"):
            (tools / name).write_bytes((ROOT / "gguf-tools" / name).read_bytes())

    def run_download(self, target, *options, ok=True, wrap=()):
        proc = subprocess.Popen([*wrap, "sh", str(self.script), target, *options], env=self.env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                start_new_session=True)
        try:
            stdout, stderr = proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            stdout, stderr = proc.communicate()
            self.fail("download_model.sh %s timed out\n%s%s" % (target, stdout, stderr))
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        self.assertEqual(proc.returncode == 0, ok, stdout + stderr)
        return stdout + stderr

    def test_quants_vision_and_existing(self):
        self.assertIn("Verifying SHA-256", self.run_download("ds41f-q2"))
        link = self.root / "ds4flash.gguf"
        self.assertEqual(link.resolve(), self.out / Q2)
        self.assertIn("Already downloaded", self.run_download("ds41f-q2"))
        out = self.run_download("ds41f-mxfp4")
        self.assertEqual(out.count("Verifying SHA-256"), 9, out)
        self.assertIn("Joining 9 shards", out)
        self.assertIn("joined 9 shards", out)
        self.assertEqual(link.resolve(), self.out / MX)
        self.assertEqual(self.joined_tensors(MX), self.shard_tensors(_MX_PATHS))
        self.assertEqual({p.name for p in self.out.iterdir()}, {Q2, MX})
        self.assertIn("Already downloaded", self.run_download("ds41f-mxfp4"))
        self.assertIn("Verifying SHA-256", self.run_download("ds41f-vision"))
        self.assertEqual(link.resolve(), self.out / MX)
        self.assertIn("Verifying SHA-256", self.run_download("ds41f-dfly2"))
        self.assertEqual(link.resolve(), self.out / MX)
        self.assertIn("Already downloaded", self.run_download("ds41f-dfly2"))
        self.assertIn("Verifying SHA-256", self.run_download("glm53-dfly2"))
        self.assertEqual(link.resolve(), self.out / MX)
        self.assertIn("Already downloaded", self.run_download("glm53-dfly2"))
        self.assertIn("Verifying SHA-256", self.run_download("hy4-dfly2"))
        self.assertEqual(link.resolve(), self.out / MX)
        self.assertIn("Already downloaded", self.run_download("hy4-dfly2"))
        self.assertIn("Verifying SHA-256", self.run_download("muse-spark-vision"))
        self.assertEqual(link.resolve(), self.out / MX)
        self.assertTrue((self.out / MUSE_VISION).is_file())
        self.assertFalse((self.out / MUSE_VISION_REMOTE).exists())
        self.assertIn("Already downloaded", self.run_download("muse-spark-vision"))
        self.assertIn("Verifying SHA-256", self.run_download("muse-spark-dflash2"))
        self.assertEqual(link.resolve(), self.out / MX)
        self.assertIn("Already downloaded", self.run_download("muse-spark-dflash2"))

    def test_truncated_and_corrupt_artifacts(self):
        self.out.mkdir()
        for target, name in (("ds41f-q2", Q2), ("ds41f-mxfp4", MX_SHARDS[0]), ("ds41f-vision", VISION),
                             ("ds41f-dfly2", DS41_DFLY2), ("glm53-dfly2", GLM53_DFLY2),
                             ("hy4-dfly2", HY4_DFLY2), ("muse-spark-dflash2", MUSE_DFLASH2),
                             ("qwen38-q2", QWEN_Q2), ("qwen38-q4k", QWEN_Q4),
                             ("ergo-q2", ERGO_Q2_SHARDS[0]), ("ergo-iq2-mxfp4", ERGO_FRESH_SHARDS[0]), ("ergo-mxfp4", ERGO_MX_SHARDS[0]), ("ergo-dspark", ERGO_DSPARK)):
            with self.subTest(target=target):
                path = self.out / name
                path.write_bytes(b"short")
                self.assertIn("Incorrect file size", self.run_download(target, ok=False))
                self.assertFalse((self.root / "ds4flash.gguf").exists())
                path.write_bytes(b"x" * len(payload(name)))
                self.assertIn("Checksum mismatch", self.run_download(target, ok=False))
                self.assertFalse((self.root / "ds4flash.gguf").exists())

    def test_qwen_is_one_verified_file(self):
        for target, name in (("qwen38-q2", QWEN_Q2), ("qwen38-q4k", QWEN_Q4)):
            self.assertIn("Verifying SHA-256", self.run_download(target))
            self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / name)
            self.assertEqual((self.out / name).read_bytes(), payload(name))
        self.assertEqual({p.name for p in self.out.iterdir()}, {QWEN_Q2, QWEN_Q4})
        self.assertIn("Already downloaded", self.run_download("qwen38-iq2"))
        self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / QWEN_Q2)
        self.assertNotIn("--ple", self.run_download("--help"))

    def test_failure_does_not_replace_link(self):
        self.run_download("ds41f-q2")
        self.env["FAIL_DOWNLOAD"] = "1"
        self.run_download("ds41f-mxfp4", ok=False)
        self.run_download("ds41f-vision", ok=False)
        self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / Q2)

    def test_partial_resumes_via_curl_and_completes_full_part(self):
        self.out.mkdir()
        data = payload(Q2)
        part = self.out / (Q2 + ".part")
        part.write_bytes(data[:5])
        self.run_download("ds41f-q2", "--check")
        out = self.run_download("ds41f-q2")
        self.assertIn("Verifying SHA-256", out)
        self.assertEqual((self.out / Q2).read_bytes(), data)
        self.assertFalse(part.exists())
        (self.out / Q2).unlink()
        part.write_bytes(data)
        self.env["FAIL_CURL"] = "1"
        out = self.run_download("ds41f-q2")
        self.assertIn("Verifying SHA-256", out)
        self.assertEqual((self.out / Q2).read_bytes(), data)
        self.assertFalse(part.exists())
        (self.out / Q2).unlink()
        del self.env["FAIL_CURL"]
        for bad, said in ((b"x" * len(data), "Checksum mismatch"), (b"x" * (len(data) + 5), "Incorrect file size")):
            with self.subTest(said=said):
                part.write_bytes(bad)
                out = self.run_download("ds41f-q2", ok=False)
                self.assertIn(said, out)
                self.assertIn("run the same command again", out)
                self.assertFalse((self.out / Q2).exists())
                self.assertFalse(part.exists(), "a part that can never verify is kept, so every retry fails the same way")
                self.assertIn("Verifying SHA-256", self.run_download("ds41f-q2"))
                self.assertEqual((self.out / Q2).read_bytes(), data)
                (self.out / Q2).unlink()

    def test_mxfp4_refuses_a_corrupt_shard_and_keeps_its_shards_without_room(self):
        self.run_download("ds41f-q2")
        link = self.root / "ds4flash.gguf"
        (self.out / MX_SHARDS[3]).write_bytes(b"x" * len(payload(MX_SHARDS[3])))
        self.assertIn("Checksum mismatch", self.run_download("ds41f-mxfp4", ok=False))
        self.assertEqual(link.resolve(), self.out / Q2)
        self.assertFalse((self.out / MX).exists())
        for name, path in zip(MX_SHARDS, _MX_PATHS):
            (self.out / name).write_bytes(Path(path).read_bytes())
        (self.bin / "sitecustomize.py").write_text(
            "import shutil\nfrom collections import namedtuple\n"
            "shutil.disk_usage = lambda _: namedtuple('usage', 'total used free')(1, 1, 0)\n")
        self.env["PYTHONPATH"] = str(self.bin)
        self.env["DS4_JOIN_FREE_BYTES"] = "0"
        self.assertIn("not enough free space", self.run_download("ds41f-mxfp4", ok=False))
        self.assertEqual({p.name for p in self.out.iterdir()}, {Q2} | set(MX_SHARDS))
        self.assertEqual(link.resolve(), self.out / Q2)
        del self.env["PYTHONPATH"]
        del self.env["DS4_JOIN_FREE_BYTES"]
        self.env["FAIL_DOWNLOAD"] = "1"
        out = self.run_download("ds41f-mxfp4")
        self.assertNotIn("Downloading", out)
        self.assertEqual(self.joined_tensors(MX), self.shard_tensors(_MX_PATHS))
        self.assertEqual(link.resolve(), self.out / MX)

    def joined_tensors(self, name=MUSE):
        sys.path.insert(0, str(ROOT / "gguf-tools"))
        import gguf_header
        info = gguf_header.parse(str(self.out / name))
        got = {}
        with (self.out / name).open("rb") as f:
            for t in info["tensors"]:
                f.seek(info["data_start"] + t["offset"])
                got[t["name"]] = f.read(t["bytes"])
        return got

    def shard_tensors(self, paths):
        want = {}
        for path in paths:
            sys.path.insert(0, str(ROOT / "gguf-tools"))
            import gguf_header
            info = gguf_header.parse(path)
            with open(path, "rb") as f:
                for t in info["tensors"]:
                    f.seek(info["data_start"] + t["offset"])
                    want[t["name"]] = f.read(t["bytes"])
        return want

    def test_muse_spark_fetches_six_shards_and_joins_them(self):
        out = self.run_download("muse-spark-iq2xxs")
        self.assertEqual(out.count("Verifying SHA-256"), 6, out)
        self.assertIn("Joining 6 shards", out)
        self.assertIn("joined 6 shards", out)
        self.assertIn("Muse Spark, 2 layers", out)
        self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / MUSE)
        self.assertEqual(self.joined_tensors(), self.shard_tensors(_MUSE_PATHS))
        self.assertEqual({p.name for p in self.out.iterdir()}, {MUSE})
        self.assertIn("Already downloaded", self.run_download("muse-spark-iq2xxs"))

    def test_muse_spark_mxfp4_fetches_ten_shards_and_joins_them(self):
        out = self.run_download("muse-spark-mxfp4")
        self.assertEqual(out.count("Verifying SHA-256"), 10, out)
        self.assertIn("Joining 10 shards", out)
        self.assertIn("joined 10 shards", out)
        self.assertIn("Muse Spark, 2 layers", out)
        self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / MUSE_MX)
        self.assertEqual(self.joined_tensors(MUSE_MX), self.shard_tensors(_MUSE_MX_PATHS))
        self.assertEqual({p.name for p in self.out.iterdir()}, {MUSE_MX})
        self.assertIn("Already downloaded", self.run_download("muse-spark-mxfp4"))

    def test_ergo_targets_and_fifteen_shard_join(self):
        out_q2 = self.run_download("ergo-q2")
        self.assertEqual(out_q2.count("Verifying SHA-256"), 8, out_q2)
        self.assertIn("Joining 8 shards", out_q2)
        self.assertIn("joined 8 shards", out_q2)
        link = self.root / "ds4flash.gguf"
        self.assertEqual(link.resolve(), self.out / ERGO_Q2)
        self.assertEqual(self.joined_tensors(ERGO_Q2), self.shard_tensors(_ERGO_Q2_PATHS))
        self.assertIn("Already downloaded", self.run_download("ergo"))
        saved_hf = self.env["DS4_HF_CMD"]
        saved_curl = self.env["DS4_CURL_CMD"]
        self.env["DS4_HF_CMD"] = str(self.bin / "no-hf")
        self.run_download("ergo-q2", "--check")
        self.run_download("ergo-mxfp4", "--check")
        self.run_download("ergo-iq2-mxfp4", "--check")
        self.env["DS4_CURL_CMD"] = str(self.bin / "no-curl")
        self.assertIn(ERGO_MX_SHARDS[0], self.run_download("ergo-mxfp4", "--check", ok=False))
        self.assertIn(ERGO_FRESH_SHARDS[0], self.run_download("ergo-iq2-mxfp4", "--check", ok=False))
        self.env["DS4_HF_CMD"] = saved_hf
        self.env["DS4_CURL_CMD"] = saved_curl
        out = self.run_download("ergo-mxfp4")
        self.assertEqual(out.count("Verifying SHA-256"), 15, out)
        self.assertIn("Joining 15 shards", out)
        self.assertIn("joined 15 shards", out)
        self.assertEqual(link.resolve(), self.out / ERGO_MX)
        self.assertEqual(self.joined_tensors(ERGO_MX), self.shard_tensors(_ERGO_PATHS))
        self.assertEqual({p.name for p in self.out.iterdir()}, {ERGO_Q2, ERGO_MX})
        self.assertIn("Already downloaded", self.run_download("ergo-mxfp4"))
        self.assertIn("Verifying SHA-256", self.run_download("ergo-dspark"))
        self.assertEqual(link.resolve(), self.out / ERGO_MX)
        self.assertIn("Already downloaded", self.run_download("ergo-dspark"))
        self.run_download("ergo-mxfp4", "--check")
        out_fresh = self.run_download("ergo-iq2-mxfp4")
        self.assertEqual(out_fresh.count("Verifying SHA-256"), 10, out_fresh)
        self.assertIn("Joining 10 shards", out_fresh)
        self.assertIn("joined 10 shards", out_fresh)
        self.assertEqual(link.resolve(), self.out / ERGO_FRESH)
        self.assertEqual(self.joined_tensors(ERGO_FRESH), self.shard_tensors(_ERGO_FRESH_PATHS))
        self.assertIn("Already downloaded", self.run_download("ergo-iq2-mxfp4"))
        self.run_download("ergo-iq2-mxfp4", "--check")

    def test_muse_spark_resumes_a_join_without_refetching_consumed_shards(self):
        self.out.mkdir()
        for i, path in enumerate(_MUSE_PATHS):
            (self.out / Path(path).name).write_bytes(Path(path).read_bytes())
        sys.path.insert(0, str(ROOT / "gguf-tools"))
        import gguf_header
        import gguf_join_split as j
        local = [str(self.out / Path(p).name) for p in _MUSE_PATHS]
        target = str(self.out / MUSE)
        plan = j.make_plan(local)
        with open(target + ".partial", "wb") as f:
            f.write(plan["header"])
            gguf_header.pad_to(f, plan["alignment"])
        with open(target + ".partial", "r+b") as f:
            for i in range(2):
                j.copy_block(plan, i, f)
        rec = j.plan_record(plan, local, target)
        rec["done"] = 2
        with open(target + ".partial.json", "w") as fp:
            json.dump(rec, fp)
        os.unlink(local[0])
        os.unlink(local[1])
        self.env["FAIL_DOWNLOAD"] = "1"
        out = self.run_download("muse-spark-iq2xxs")
        self.assertIn("copying block 3 of 6", out)
        self.assertNotIn("Downloading", out)
        self.assertEqual(self.joined_tensors(), self.shard_tensors(_MUSE_PATHS))
        self.assertEqual({p.name for p in self.out.iterdir()}, {MUSE})

    def test_resumes_a_join_after_the_models_folder_moved(self):
        self.assertTrue(self.joiner.is_file(), f"build {self.joiner} first (make -C engine jucee-gguf-join)")
        sys.path.insert(0, str(ROOT / "gguf-tools"))
        import gguf_header
        import gguf_join_split as j
        self.env["FAIL_DOWNLOAD"] = "1"
        for joiner in ("native", "python"):
            with self.subTest(joiner=joiner):
                if self.out.exists():
                    shutil.rmtree(self.out)
                before = self.root / "models before the move"
                before.mkdir()
                local = []
                for p in _MUSE_PATHS:
                    dst = before / Path(p).name
                    dst.write_bytes(Path(p).read_bytes())
                    local.append(str(dst))
                target = str(before / MUSE)
                plan = j.make_plan(local)
                with open(target + ".partial", "wb") as f:
                    f.write(plan["header"])
                    gguf_header.pad_to(f, plan["alignment"])
                with open(target + ".partial", "r+b") as f:
                    for i in range(2):
                        j.copy_block(plan, i, f)
                rec = j.plan_record(plan, local, target)
                rec["done"] = 2
                with open(target + ".partial.json", "w") as fp:
                    json.dump(rec, fp)
                os.unlink(local[0])
                os.unlink(local[1])
                before.rename(self.out)
                if joiner == "python":
                    (self.root / "jucee-gguf-join").unlink()
                out = self.run_download("muse-spark-iq2xxs")
                self.assertIn("copying block 3 of 6", out)
                self.assertNotIn("Downloading", out)
                self.assertEqual(self.joined_tensors(), self.shard_tensors(_MUSE_PATHS))
                self.assertEqual({p.name for p in self.out.iterdir()}, {MUSE})

    def test_native_joiner_restarts_a_stray_partial(self):
        self.assertTrue(self.joiner.is_file(), f"build {self.joiner} first (make -C engine jucee-gguf-join)")
        work = self.root / "stray"
        work.mkdir()
        for p in _MUSE_PATHS:
            (work / Path(p).name).write_bytes(Path(p).read_bytes())
        target = work / MUSE
        Path(str(target) + ".partial").write_bytes(b"left by a join cancelled before its first record")
        res = subprocess.run([str(self.joiner), str(work / Path(_MUSE_PATHS[0]).name), str(target),
                              "--delete-shards"], text=True, capture_output=True, timeout=30)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("copying block 1 of 6", res.stdout)
        self.assertEqual({p.name for p in work.iterdir()}, {MUSE})
        self.assertEqual(self.shard_tensors([str(target)]), self.shard_tensors(_MUSE_PATHS))

    def test_hy4_join_preflight_uses_unconsumed_shards(self):
        self.env["DS4_HF_CMD"] = str(self.bin / "no-hf")
        self.env["DS4_CURL_CMD"] = str(self.bin / "no-curl")
        self.env["DS4_PYTHON"] = sys.executable
        for target_id, base, joined, src_paths in (
            ("hy4-flash-q4km", HY4_BASE, HY4, _HY4_Q4_PATHS),
            ("hy4-flash-q8", HY4_Q8_BASE, HY4_Q8, _HY4_Q8_PATHS),
        ):
            with self.subTest(target=target_id):
                if self.out.exists():
                    for p in self.out.iterdir():
                        p.unlink()
                else:
                    self.out.mkdir()
                self.assertIn(f"{base}-00001-of-00002.gguf",
                              self.run_download(target_id, "--check", ok=False))
                paths = []
                for p in src_paths:
                    dst = self.out / Path(p).name
                    dst.write_bytes(Path(p).read_bytes())
                    paths.append(str(dst))
                want = self.shard_tensors(paths)
                import gguf_header
                import gguf_join_split as j
                target = str(self.out / joined)
                plan = j.make_plan(paths)
                with open(target + ".partial", "wb") as f:
                    f.write(plan["header"])
                    gguf_header.pad_to(f, plan["alignment"])
                with open(target + ".partial", "r+b") as f:
                    j.copy_block(plan, 0, f)
                rec = j.plan_record(plan, paths, target)
                rec["done"] = 1
                (self.out / (joined + ".partial.json")).write_text(json.dumps(rec))
                os.unlink(paths[0])
                self.run_download(target_id, "--check")
                self.assertFalse((self.out / joined).exists())
                self.run_download(target_id)
                self.assertEqual(self.joined_tensors(joined), want)
                self.assertEqual({p.name for p in self.out.iterdir()}, {joined})
                self.run_download(target_id, "--check")

    def test_hy4_dfly2_checks_consumed_source_spans(self):
        sys.path.insert(0, str(ROOT / "gguf-tools"))
        try:
            import dfly2_convert as d
        except ModuleNotFoundError as exc:
            if exc.name != "numpy":
                raise
            self.skipTest("DFly2 conversion needs numpy")
        tools = self.root / "gguf-tools"
        for name in ("dfly2_convert.py", "glm53_quantize.py", "glm53_manifest.py", "gguf_bf16_to_q8_0.py"):
            (tools / name).write_bytes((ROOT / "gguf-tools" / name).read_bytes())
        snapshot = self.root / "HY4 snapshot"
        snapshot.mkdir()
        self.out.mkdir()
        self.env.update(HY4_DFLY2_SNAPSHOT_DIR=str(snapshot), DS4_PYTHON=sys.executable,
                        DS4_HF_CMD=str(self.bin / "no-hf"))
        cfg = {
            "hidden_size": 32, "num_attention_heads": 2, "q_lora_rank": 32, "kv_lora_rank": 32,
            "qk_nope_head_dim": 32, "qk_rope_head_dim": 32, "v_head_dim": 32, "vocab_size": 128,
            "rms_norm_eps": 1e-5, "num_hidden_layers": 5, "dfly_num_hidden_layers": 5,
            "dfly_mtp_fusion": "slot0", "dfly_enable_hidden_correction": True, "dfly_mask_token_id": 0,
            "dfly_target_index_layer": list(range(5)), "dfly_target_kv_layers": list(range(5)),
            "dfly_target_index_topk": 2048, "layer_types": ["deepseek_sparse_attention"] * 5,
        }
        config = snapshot / "config.json"
        config.write_text(json.dumps(cfg))
        shard = snapshot / "model-00148-of-00148.safetensors"
        gate = d.SRC + "mtp_fusion.gate"
        kv = d.SRC + "0.self_attn.kv_b_proj.weight"
        payload = bytearray()
        header = {}
        for name, (shape, _) in d.expected_tensors(cfg).items():
            start = len(payload)
            n = math.prod(shape)
            if name == gate:
                payload += struct.pack("<H", 0x3F00) + struct.pack("<H", 0x4000) * (n - 1)
            elif name == kv:
                data = bytearray(2 * n)
                for h in range(2):
                    struct.pack_into("<H", data, 2 * ((64 * h + 1) * 32 + 3), 0x3F80 + h * 0x80)
                    struct.pack_into("<H", data, 2 * ((64 * h + 34) * 32 + 4), 0x4080 + h * 0x80)
                payload += data
            elif name == d.SRC + "mtp_fusion.eh_proj.weight":
                payload += struct.pack("<H", 0x3F80) * n
            else:
                payload += bytes(2 * n)
            header[name] = {"shape": shape, "dtype": "BF16", "data_offsets": [start, len(payload)]}
        header["model.unrelated.weight"] = {"shape": [1], "dtype": "BF16",
                                            "data_offsets": [len(payload), len(payload) + 2]}

        def write_shard():
            blob = json.dumps(header).encode()
            with shard.open("wb") as f:
                f.write(struct.pack("<Q", len(blob)))
                f.write(blob)
                f.write(payload)

        def run_convert(out_path, *extra, ok=True):
            proc = subprocess.run([sys.executable, str(tools / "dfly2_convert.py"), str(config), str(shard),
                                   str(out_path), *extra], text=True, capture_output=True, timeout=30)
            self.assertEqual(proc.returncode == 0, ok, proc.stdout + proc.stderr)
            return proc.stdout + proc.stderr

        gate_start = header[gate]["data_offsets"][0]
        for name, offsets in (
            (gate, [gate_start, gate_start + 2]),
            (kv, [len(payload) - 8191, len(payload) + 1]),
            (gate, header[d.SRC + "final_norm.weight"]["data_offsets"]),
        ):
            with self.subTest(name=name):
                old = header[name]["data_offsets"]
                header[name]["data_offsets"] = offsets
                write_shard()
                run_convert(self.out / HY4_DFLY2, ok=False)
                self.assertFalse((self.out / HY4_DFLY2).exists())
                self.assertFalse((self.out / (HY4_DFLY2 + ".partial")).exists())
                header[name]["data_offsets"] = old
        with self.subTest(gate="nonfinite"):
            saved = struct.unpack_from("<H", payload, gate_start)[0]
            struct.pack_into("<H", payload, gate_start, 0x7FC0)
            write_shard()
            run_convert(self.out / HY4_DFLY2, ok=False)
            self.assertFalse((self.out / HY4_DFLY2).exists())
            struct.pack_into("<H", payload, gate_start, saved)
        write_shard()
        run_convert(self.out / HY4_DFLY2)

        def value(tensors, name, row, width, col):
            block = (row * width + col) // 32 * 34
            scale, *quants = struct.unpack_from("<e32b", tensors[name], block)
            return scale * quants[col % 32]

        bf16 = "drafter-bf16.gguf"
        proc = subprocess.run([sys.executable, str(tools / "dfly2_convert.py"), str(config), str(shard),
                               str(self.out / bf16), "--bf16"], text=True, capture_output=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        bf16_tensors = self.joined_tensors(bf16)
        self.assertEqual(bf16_tensors["blk.0.attn_q_a.weight"], bytes(2 * 32 * 32))
        result = self.joined_tensors(HY4_DFLY2)
        for name in ("blk.0.attn_k_b.weight", "blk.0.attn_v_b.weight", "mtp_fusion.eh_proj.weight"):
            self.assertEqual(result[name], bf16_tensors[name])

        for h in range(2):
            self.assertAlmostEqual(value(result, "blk.0.attn_k_b.weight", h * 32 + 3, 32, 1),
                                   2.0**h, delta=0.001)
            self.assertEqual(value(result, "blk.0.attn_k_b.weight", h * 32 + 1, 32, 3), 0)
            self.assertAlmostEqual(value(result, "blk.0.attn_v_b.weight", h * 32 + 2, 32, 4),
                                   4.0 * 2**h, delta=0.001)
        self.assertAlmostEqual(value(result, "mtp_fusion.eh_proj.weight", 0, 64, 63), 0.5, delta=0.001)
        self.assertAlmostEqual(value(result, "mtp_fusion.eh_proj.weight", 1, 64, 63), 2.0, delta=0.001)
        self.assertFalse((self.root / "ds4flash.gguf").exists())

    def test_muse_spark_q8_split_lands_as_ten_shards_and_the_matrix(self):
        out = self.run_download("muse-spark-q8-split")
        self.assertEqual(out.count("Verifying SHA-256"), 11, out)
        self.assertNotIn("Joining", out)
        folder = self.out / Q8_DIR
        self.assertEqual({p.name for p in folder.iterdir()}, set(Q8_SHARDS) | {IMATRIX})
        self.assertEqual({p.name for p in self.out.iterdir()}, {Q8_DIR})
        for name, path in zip(Q8_SHARDS, _Q8_PATHS):
            self.assertEqual((folder / name).read_bytes(), Path(path).read_bytes(), name)
        self.assertFalse((self.root / "ds4flash.gguf").exists())
        self.assertIn(f"The source for recipes/muse-spark-q2k-q4k.sh: {folder / Q8_SHARDS[0]}", out)
        again = self.run_download("muse-spark-q8-split")
        self.assertEqual(again.count("Already downloaded"), 11, again)
        self.assertNotIn("Downloading", again)
        listing = self.run_download("--list-tsv")
        row = [l for l in listing.splitlines() if l.startswith("muse-spark-q8-split\t")]
        self.assertEqual(len(row), 1, listing)
        fields = row[0].split("\t")
        self.assertEqual(fields[2], "814 GiB")
        self.assertEqual(fields[4], f"{Q8_DIR}/{Q8_SHARDS[0]}")
        self.assertEqual(fields[6], "0")

    def test_no_link_inside_an_app_bundle(self):
        resources = Path(self.tmp.name).resolve() / "Jucee.app" / "Contents" / "Resources"
        resources.mkdir(parents=True)
        (resources / "download_model.sh").write_text(self.script.read_text())
        self.script = resources / "download_model.sh"
        out = self.run_download("ds41f-q2")
        self.assertIn("Not linked: " + str(resources) + " is inside an app bundle.", out)
        self.assertEqual([p.name for p in resources.iterdir()], ["download_model.sh"])
        self.assertTrue((self.out / Q2).is_file())

    def test_help_and_invalid_target(self):
        help_text = self.run_download("--help")
        self.assertIn("muse-spark-iq2xxs", help_text)
        self.assertIn("ds41f-q2", help_text)
        self.assertIn("ds41f-mxfp4", help_text)
        self.assertNotIn("ds41f-q4", help_text)
        self.assertIn("ds41f-vision", help_text)
        self.assertIn("ds41f-dfly2", help_text)
        self.assertNotIn("ds41f-dspark", help_text)
        self.assertIn("./download_model.sh glm53-dfly2", help_text)
        self.assertIn("./download_model.sh hy4-dfly2", help_text)
        self.assertIn("./download_model.sh ergo-q2", help_text)
        self.assertIn("./download_model.sh ergo-iq2-mxfp4", help_text)
        self.assertIn("./download_model.sh ergo-mxfp4", help_text)
        self.assertIn("./download_model.sh ergo-dspark", help_text)
        listed = {l.split("\t")[0] for l in self.run_download("--list-tsv").splitlines()}
        parked = {l.split("\t")[0] for l in self.run_download("--list-tsv-parked").splitlines()}
        self.assertFalse(listed & parked, listed & parked)
        for target in ("ds4f-q2", "ds4f-q2-q4", "ds4f-q4", "ds4f-mxfp4", "ds4f-dspark",
                       "ds4f-vision-q2", "ds4f-vision-q2-q4", "ds4f-vision-mxfp4", "ds4f-vision-encoder",
                       "ds4f-vision-dspark",
                       "glm53-full-q2", "glm53-full-q2-q4", "glm53full-dflash2", "pro-q2-imatrix",
                       "pro-q4-layers00-30", "pro-q4-layers31-output", "pro-q4-split", "glm-unsloth-q4",
                       "glm-antirez-iq2xxs", "glm-antirez-q2", "glm-antirez-q4"):
            self.assertNotIn(target, listed)
            self.assertIn(target, parked)
            self.assertIn(target, help_text)
        self.assertIn("glm53-q2", listed)
        self.assertIn("glm53-dfly2", listed)
        self.assertNotIn("glm53-dflash2", listed)
        self.assertNotIn("glm53-dflash2", parked)
        self.assertIn("ds41f-dfly2", listed)
        self.assertNotIn("ds41f-dspark", listed)
        self.assertIn("hy4-dfly2", listed)
        self.assertIn("ergo-q2", listed)
        self.assertIn("ergo-iq2-mxfp4", listed)
        self.assertIn("ergo-mxfp4", listed)
        self.assertIn("ergo-dspark", listed)
        self.assertIn("Unknown model", self.run_download("nonexistent", ok=False))
        self.assertFalse(self.out.exists())

    def test_token_is_passed_in_env_not_argv(self):
        log = self.root / "seen_token"
        self.env["HF_TOKEN_LOG"] = str(log)
        self.env["HF_TOKEN"] = "hf_from_env"
        self.run_download("ds41f-q2")
        self.assertEqual(log.read_text(), "hf_from_env")
        (self.out / Q2).unlink()
        self.env["HF_TOKEN"] = ""
        self.run_download("ds41f-q2", "--token", "hf_from_flag")
        self.assertEqual(log.read_text(), "hf_from_flag")

    def test_native_joiner_parity_resume_and_errors(self):
        self.assertTrue(self.joiner.is_file(), f"build {self.joiner} first (make -C engine jucee-gguf-join)")
        py_join = ROOT / "gguf-tools" / "gguf_join_split.py"
        work = self.root / "join-parity"
        work.mkdir()
        for label, src_paths, base in (("muse", _MUSE_PATHS, MUSE_BASE), ("ergo", _ERGO_PATHS, ERGO_MX_BASE)):
            with self.subTest(split=label):
                sub = work / label
                sub.mkdir()
                for p in src_paths:
                    (sub / Path(p).name).write_bytes(Path(p).read_bytes())
                first = sub / Path(src_paths[0]).name
                out_py = sub / f"{base}-py.gguf"
                out_c = sub / f"{base}-c.gguf"
                r1 = subprocess.run([sys.executable, str(py_join), str(first), str(out_py)],
                                    text=True, capture_output=True, timeout=30)
                self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
                r2 = subprocess.run([str(self.joiner), str(first), str(out_c)],
                                    text=True, capture_output=True, timeout=30)
                self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
                self.assertEqual(out_c.read_bytes(), out_py.read_bytes())

        cafe = work / "caf\u00e9"
        cafe.mkdir()
        local = []
        for p in _MUSE_PATHS:
            dst = cafe / Path(p).name
            dst.write_bytes(Path(p).read_bytes())
            local.append(str(dst))
        target = cafe / MUSE
        sys.path.insert(0, str(ROOT / "gguf-tools"))
        import gguf_header
        import gguf_join_split as j
        plan = j.make_plan(local)
        with open(str(target) + ".partial", "wb") as f:
            f.write(plan["header"])
            gguf_header.pad_to(f, plan["alignment"])
        with open(str(target) + ".partial", "r+b") as f:
            for i in range(2):
                j.copy_block(plan, i, f)
        rec = j.plan_record(plan, local, str(target))
        rec["done"] = 2
        sidecar = Path(str(target) + ".partial.json")
        sidecar.write_text(json.dumps(rec, ensure_ascii=True))
        os.unlink(local[0])
        os.unlink(local[1])
        done_missing = subprocess.run([str(self.joiner), "--done", str(cafe / "none.json")],
                                      text=True, capture_output=True, timeout=10)
        self.assertEqual(done_missing.returncode, 0)
        self.assertEqual(done_missing.stdout.strip(), "0")
        done_two = subprocess.run([str(self.joiner), "--done", str(sidecar)],
                                  text=True, capture_output=True, timeout=10)
        self.assertEqual(done_two.returncode, 0)
        self.assertEqual(done_two.stdout.strip(), "2")
        res = subprocess.run([str(self.joiner), local[0], str(target), "--delete-shards"],
                             text=True, capture_output=True, timeout=30)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("copying block 3 of 6", res.stdout)
        self.assertEqual({p.name for p in cafe.iterdir()}, {MUSE})
        self.assertEqual(target.read_bytes(), (work / "muse" / f"{MUSE_BASE}-py.gguf").read_bytes())

        err_dir = work / "errors"
        err_dir.mkdir()
        for p in _MUSE_PATHS:
            (err_dir / Path(p).name).write_bytes(Path(p).read_bytes())
        first_err = err_dir / Path(_MUSE_PATHS[0]).name
        out_err = err_dir / MUSE
        low_env = dict(os.environ, DS4_JOIN_FREE_BYTES="0")
        low = subprocess.run([str(self.joiner), str(first_err), str(out_err), "--delete-shards"],
                             env=low_env, text=True, capture_output=True, timeout=10)
        self.assertNotEqual(low.returncode, 0)
        self.assertIn("not enough free space", low.stderr)
        self.assertEqual(len(list(err_dir.iterdir())), 6)
        (err_dir / Path(_MUSE_PATHS[2]).name).write_bytes(b"NOTG")
        bad = subprocess.run([str(self.joiner), str(first_err), str(out_err)],
                             text=True, capture_output=True, timeout=10)
        self.assertNotEqual(bad.returncode, 0)
        self.assertFalse(out_err.exists())
        (err_dir / Path(_MUSE_PATHS[2]).name).unlink()
        miss = subprocess.run([str(self.joiner), str(first_err), str(out_err)],
                              text=True, capture_output=True, timeout=10)
        self.assertNotEqual(miss.returncode, 0)
        self.assertIn("missing shard", miss.stderr)
        out_err.write_bytes(b"existing")
        dup = subprocess.run([str(self.joiner), str(first_err), str(out_err)],
                             text=True, capture_output=True, timeout=10)
        self.assertNotEqual(dup.returncode, 0)
        self.assertIn("exists", dup.stderr)
        bad_esc = work / "bad-esc.json"
        bad_esc.write_bytes(b'{"done":0,"out":"abc\\')
        esc_r = subprocess.run([str(self.joiner), "--done", str(bad_esc)],
                               text=True, capture_output=True, timeout=10)
        self.assertNotEqual(esc_r.returncode, 0)
        self.assertIn("unterminated escape", esc_r.stderr)

    def test_python_search_never_starts_apples_python_stub(self):
        developer = self.root / "developer without tools"
        (developer / "usr" / "bin").mkdir(parents=True)
        calls = self.root / "developer tool calls"
        xcrun = developer / "usr" / "bin" / "xcrun"
        xcrun.write_text(f'#!/bin/sh\nprintf "%s\\n" "$*" >> "{calls}"\nexit 1\n')
        xcrun.chmod(0o755)
        (self.root / "jucee-gguf-join").unlink(missing_ok=True)
        self.env.pop("DS4_PYTHON", None)
        self.env.pop("DS4_JOINER", None)
        self.env.update(DEVELOPER_DIR=str(developer), DS4_HF_CMD=str(self.bin / "no-hf"),
                        DS4_CURL_CMD="/usr/bin/curl")
        hidden = " ".join(f'(literal "{p}")' for p in ("/opt/homebrew/bin/python3", "/usr/local/bin/python3"))
        stock_mac = ("/usr/bin/sandbox-exec", "-p", f"(version 1)(allow default)(deny file-read* {hidden})")
        linked = self.root / "folder linking the stub"
        linked.mkdir()
        (linked / "python3").symlink_to("/usr/bin/python3")
        subprocess.run([str(linked / "python3"), "-c", "pass"], env=self.env, capture_output=True, timeout=30)
        self.assertTrue(calls.exists(), "the recorder must see the stub run, or this test proves nothing")
        calls.unlink()
        for spelled in ("/usr/bin:/bin", "/usr/bin/:/bin", "/usr/bin/../bin:/bin", f"{linked}:/usr/bin:/bin"):
            with self.subTest(path=spelled):
                calls.unlink(missing_ok=True)
                self.env["PATH"] = f"{self.bin}{os.pathsep}{spelled}"
                out = self.run_download("ds41f-mxfp4", "--check", ok=False, wrap=stock_mac)
                self.assertIn("needs jucee-gguf-join or Python 3", out)
                self.assertFalse(calls.exists(), calls.read_text() if calls.exists() else "")

    def test_stock_mac_zero_dependencies_download_and_join(self):
        self.assertTrue(self.joiner.is_file(), f"build {self.joiner} first (make -C engine jucee-gguf-join)")
        self.env["DS4_HF_CMD"] = str(self.bin / "no-hf")
        self.env["DS4_PYTHON"] = str(self.bin / "no-python")
        release_targets = (
            "ds41f-q2", "ds41f-mxfp4", "ds41f-vision", "ds41f-dfly2",
            "glm53-q2", "glm53-q4", "glm53-vision", "glm53-dfly2",
            "qwen38-q2", "qwen38-q4k", "qwen38-vision",
            "hy4-flash-q4km", "hy4-flash-q8", "hy4-vision", "hy4-dfly2",
            "muse-spark-iq2xxs", "muse-spark-mxfp4", "muse-spark-dflash2",
            "ergo-q2", "ergo-iq2-mxfp4", "ergo-mxfp4", "ergo-dspark",
        )
        for t in release_targets:
            with self.subTest(check=t):
                self.run_download(t, "--check")

        curl_log = self.root / "curl_token"
        curl_args_log = self.root / "curl_args"
        self.env["CURL_TOKEN_LOG"] = str(curl_log)
        self.env["CURL_ARGS_LOG"] = str(curl_args_log)
        out_q2 = self.run_download("ds41f-q2", "--token", "hf_curl_secret")
        self.assertIn("Verifying SHA-256", out_q2)
        self.assertIn("Authorization: Bearer hf_curl_secret", curl_log.read_text())
        self.assertIn("-sS", curl_args_log.read_text())
        self.assertNotIn("--progress-meter", curl_args_log.read_text())
        self.assertEqual((self.out / Q2).read_bytes(), payload(Q2))
        self.assertIn("Already downloaded", self.run_download("ds41f-q2"))
        del self.env["CURL_TOKEN_LOG"]
        del self.env["CURL_ARGS_LOG"]

        self.assertIn("Verifying SHA-256", self.run_download("hy4-dfly2"))
        self.assertEqual((self.out / HY4_DFLY2).read_bytes(), payload(HY4_DFLY2))
        self.assertIn("Verifying SHA-256", self.run_download("muse-spark-dflash2"))
        self.assertEqual((self.out / MUSE_DFLASH2).read_bytes(), payload(MUSE_DFLASH2))

        out_muse = self.run_download("muse-spark-iq2xxs")
        self.assertEqual(out_muse.count("Verifying SHA-256"), 6, out_muse)
        self.assertIn("joined 6 shards", out_muse)
        self.assertEqual(self.joined_tensors(MUSE), self.shard_tensors(_MUSE_PATHS))

        out_ergo = self.run_download("ergo-mxfp4")
        self.assertEqual(out_ergo.count("Verifying SHA-256"), 15, out_ergo)
        self.assertIn("joined 15 shards", out_ergo)
        self.assertEqual(self.joined_tensors(ERGO_MX), self.shard_tensors(_ERGO_PATHS))
        self.assertEqual({p.name for p in self.out.iterdir()},
                         {Q2, HY4_DFLY2, MUSE_DFLASH2, MUSE, ERGO_MX})

        self.env["DS4_PYTHON"] = sys.executable
        for unusable in (self.bin / "no-joiner", self.bin):
            with self.subTest(joiner=unusable.name):
                self.env["DS4_JOINER"] = str(unusable)
                refused = self.run_download("ds41f-mxfp4", "--check", ok=False)
                self.assertIn("DS4_JOINER names", refused)
                self.assertIn("jucee-gguf-join", refused)
                self.assertIn("DS4_JOINER names", self.run_download("ds41f-mxfp4", ok=False))
                self.assertFalse((self.out / MX).exists())
        self.env["DS4_PYTHON"] = str(self.bin / "no-python")
        del self.env["DS4_JOINER"]
        self.env["DS4_CURL_CMD"] = str(self.bin / "no-curl")
        self.assertIn(QWEN_Q2, self.run_download("qwen38-q2", "--check", ok=False))

    def test_native_joiner_all_kv_types_and_alignment64(self):
        self.assertTrue(self.joiner.is_file(), f"build {self.joiner} first (make -C engine jucee-gguf-join)")
        py_join = ROOT / "gguf-tools" / "gguf_join_split.py"
        work = self.root / "kv-align64"
        work.mkdir()
        kvs = [
            ("general.architecture", fx.STR, "ergo"),
            ("general.alignment", fx.U32, 64),
            ("k.u8", fx.U8, 250),
            ("k.i8", fx.I8, -42),
            ("k.u16", fx.U16, 65000),
            ("k.i16", fx.I16, -12345),
            ("k.u32", fx.U32, 4000000000),
            ("k.i32", fx.I32, -123456789),
            ("k.f32", fx.F32, 3.25),
            ("k.bool", fx.BOOL, 1),
            ("k.u64", fx.U64, 1 << 40),
            ("k.i64", fx.I64, -(1 << 40)),
            ("k.f64", fx.F64, 2.718281828459045),
            ("tokenizer.ggml.tokens", fx.ARR, (fx.STR, [f"tok_{i}" for i in range(5000)])),
            ("tokenizer.ggml.scores", fx.ARR, (fx.F32, [float(i) * 0.25 for i in range(256)])),
            ("k.nested_arr", fx.ARR, (fx.ARR, [(fx.U16, [1, 2, 3]), (fx.U16, [4, 5])])),
        ]
        s1_tensors = [("blk.0.attn_q.weight", [256], fx.Q8_0, None), ("blk.0.ffn_gate.weight", [256], fx.IQ2_XXS, None)]
        s2_tensors = [("blk.1.ffn_down.weight", [256], fx.Q2_K, None), ("blk.1.norm.weight", [32], fx.BF16, None)]
        paths = []
        for idx, (skvs, stensors) in enumerate((
            (kvs, []),
            ([("general.architecture", fx.STR, "ergo"), ("general.alignment", fx.U32, 64)], s1_tensors),
            ([("general.architecture", fx.STR, "ergo"), ("general.alignment", fx.U32, 64)], s2_tensors),
        )):
            full_kvs = skvs + [("split.no", fx.U16, idx), ("split.count", fx.U16, 3), ("split.tensors.count", fx.I32, 4)]
            paths.append(fx.write_gguf(str(work / f"RichSplit-{idx + 1:05d}-of-00003.gguf"), full_kvs, stensors, alignment=64))
        out_py = work / "out-py.gguf"
        out_c = work / "out-c.gguf"
        r1 = subprocess.run([sys.executable, str(py_join), paths[0], str(out_py)],
                            text=True, capture_output=True, timeout=30)
        self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
        r2 = subprocess.run([str(self.joiner), paths[0], str(out_c)],
                            text=True, capture_output=True, timeout=30)
        self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
        self.assertEqual(out_c.read_bytes(), out_py.read_bytes())

    def test_every_listed_catalog_file_is_pinned(self):
        real_script = ROOT / "download_model.sh"
        listed = subprocess.run(["sh", str(real_script), "--list-tsv"], text=True,
                                capture_output=True, check=True, timeout=15).stdout.splitlines()
        self.assertGreaterEqual(len(listed), 23)
        joined_shards = {
            "ds41f-mxfp4": MX_SHARDS,
            "ergo-q2": ERGO_Q2_SHARDS,
            "ergo-iq2-mxfp4": ERGO_FRESH_SHARDS,
            "ergo-mxfp4": ERGO_MX_SHARDS,
            "mistral5-mxfp4": MISTRAL5_MX_SHARDS,
            "hy4-flash-q4km": HY4_SHARDS,
            "hy4-flash-q8": HY4_Q8_SHARDS,
            "muse-spark-iq2xxs": MUSE_SHARDS,
            "muse-spark-mxfp4": MUSE_MX_SHARDS,
            "muse-spark-vision": [MUSE_VISION_REMOTE],
        }
        remote_files = []
        for row in listed:
            fields = row.split("\t")
            target_id, model_out, extra = fields[0], fields[4], fields[5]
            if target_id in joined_shards:
                remote_files.extend(joined_shards[target_id])
            else:
                for rel in [model_out] + extra.split():
                    if rel:
                        remote_files.append(Path(rel).name)
        self.assertGreaterEqual(len(remote_files), 50)
        for name in remote_files:
            with self.subTest(artifact=name):
                self.assertIn(name, ARTIFACTS, f"{name} is offered in --list-tsv without a SHA-256 pin")
                size, sha = ARTIFACTS[name]
                self.assertGreater(size, 0)
                self.assertEqual(len(sha), 64)
                self.assertTrue(all(c in "0123456789abcdef" for c in sha))

    def test_native_joiner_mid_block_cancel_resume_and_bounds(self):
        self.assertTrue(self.joiner.is_file(), f"build {self.joiner} first (make -C engine jucee-gguf-join)")
        py_join = ROOT / "gguf-tools" / "gguf_join_split.py"
        sys.path.insert(0, str(ROOT / "gguf-tools"))
        import gguf_header
        import gguf_join_split as j
        work = self.root / "cancel-resume"
        work.mkdir()
        for tool_name, cmd_prefix in (("c", [str(self.joiner)]), ("py", [sys.executable, str(py_join)])):
            with self.subTest(tool=tool_name):
                sub = work / tool_name
                sub.mkdir()
                local = []
                for p in _MUSE_PATHS:
                    dst = sub / Path(p).name
                    dst.write_bytes(Path(p).read_bytes())
                    local.append(str(dst))
                target = sub / MUSE
                plan = j.make_plan(local)
                with open(str(target) + ".partial", "wb") as f:
                    f.write(plan["header"])
                    gguf_header.pad_to(f, plan["alignment"])
                with open(str(target) + ".partial", "r+b") as f:
                    j.copy_block(plan, 0, f)
                    j.copy_block(plan, 1, f)
                    f.write(b"\x55" * 19)
                rec = j.plan_record(plan, local, str(target))
                rec["done"] = 2
                sidecar = Path(str(target) + ".partial.json")
                sidecar.write_text(json.dumps(rec))
                os.unlink(local[0])
                self.assertTrue(os.path.exists(local[1]))
                if tool_name == "c":
                    wrong = subprocess.run([str(self.joiner), "--done", str(sidecar), str(sub / "other.gguf")],
                                           text=True, capture_output=True, timeout=10)
                    self.assertEqual(wrong.returncode, 0)
                    self.assertEqual(wrong.stdout.strip(), "0")
                    right = subprocess.run([str(self.joiner), "--done", str(sidecar), str(target)],
                                           text=True, capture_output=True, timeout=10)
                    self.assertEqual(right.returncode, 0)
                    self.assertEqual(right.stdout.strip(), "2")
                res = subprocess.run(cmd_prefix + [local[0], str(target), "--delete-shards"],
                                     text=True, capture_output=True, timeout=30)
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                self.assertIn("truncating partial", res.stdout)
                self.assertIn("copying block 3 of 6", res.stdout)
                self.assertEqual({p.name for p in sub.iterdir()}, {MUSE})
                self.assertEqual(self.shard_tensors([str(target)]), self.shard_tensors(_MUSE_PATHS))

        oob = work / "oob"
        oob.mkdir()
        raw_s1 = Path(_HY4_Q4_PATHS[0]).read_bytes()
        raw_s2 = Path(_HY4_Q4_PATHS[1]).read_bytes()
        info_s1 = gguf_header.parse(_HY4_Q4_PATHS[0])
        trunc_len = info_s1["data_start"] + info_s1["tensors"][0]["bytes"] - 1
        (oob / HY4_SHARDS[0]).write_bytes(raw_s1[:trunc_len])
        (oob / HY4_SHARDS[1]).write_bytes(raw_s2)
        bad_bounds = subprocess.run([str(self.joiner), str(oob / HY4_SHARDS[0]), str(oob / HY4)],
                                    text=True, capture_output=True, timeout=10)
        self.assertNotEqual(bad_bounds.returncode, 0)
        self.assertIn("past end of shard", bad_bounds.stderr)

        ovf = work / "ovf"
        ovf.mkdir()
        ovf_s1 = bytearray(raw_s1)
        name_end = raw_s1.index(b"weight.0") + len(b"weight.0")
        dims0_pos = name_end + 4
        struct.pack_into("<Q", ovf_s1, dims0_pos, 1 << 62)
        (ovf / HY4_SHARDS[0]).write_bytes(bytes(ovf_s1))
        (ovf / HY4_SHARDS[1]).write_bytes(raw_s2)
        bad_ovf = subprocess.run([str(self.joiner), str(ovf / HY4_SHARDS[0]), str(ovf / HY4)],
                                 text=True, capture_output=True, timeout=10)
        self.assertNotEqual(bad_ovf.returncode, 0)
        self.assertIn("overflow", bad_ovf.stderr)

        far = work / "offset-past-2-64"
        far.mkdir()
        far_s1 = bytearray(raw_s1)
        n_dims = struct.unpack_from("<I", raw_s1, name_end)[0]
        self.assertIn(n_dims, (1, 2, 3, 4))
        offset_pos = name_end + 4 + 8 * n_dims + 4
        self.assertEqual(struct.unpack_from("<Q", raw_s1, offset_pos)[0], info_s1["tensors"][0]["offset"])
        struct.pack_into("<Q", far_s1, offset_pos, (1 << 64) - 32)
        (far / HY4_SHARDS[0]).write_bytes(bytes(far_s1))
        (far / HY4_SHARDS[1]).write_bytes(raw_s2)
        bad_far = subprocess.run([str(self.joiner), str(far / HY4_SHARDS[0]), str(far / HY4)],
                                 text=True, capture_output=True, timeout=10)
        self.assertNotEqual(bad_far.returncode, 0)
        self.assertIn("past end of shard", bad_far.stderr)
        self.assertFalse((far / HY4).exists())

        nul = work / "nul-in-name"
        nul.mkdir()
        nul_s1 = bytearray(raw_s1)
        nul_s1[name_end - 2] = 0
        (nul / HY4_SHARDS[0]).write_bytes(bytes(nul_s1))
        (nul / HY4_SHARDS[1]).write_bytes(raw_s2)
        bad_nul = subprocess.run([str(self.joiner), str(nul / HY4_SHARDS[0]), str(nul / HY4)],
                                 text=True, capture_output=True, timeout=10)
        self.assertGreater(bad_nul.returncode, 0, bad_nul.stderr)
        self.assertIn("NUL", bad_nul.stderr)
        self.assertFalse((nul / HY4).exists())

        deep = work / "deep-arrays"
        deep.mkdir()
        depth = 300000
        header = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1) + b"x" + struct.pack("<I", 9)
        header += struct.pack("<IQ", 9, 1) * depth + struct.pack("<IQ", 4, 0)
        for shard in ("deep-00001-of-00002.gguf", "deep-00002-of-00002.gguf"):
            (deep / shard).write_bytes(header)
        bad_deep = subprocess.run([str(self.joiner), str(deep / "deep-00001-of-00002.gguf"), str(deep / "deep.gguf")],
                                  text=True, capture_output=True, timeout=30)
        self.assertGreater(bad_deep.returncode, 0, f"exit {bad_deep.returncode}: {bad_deep.stderr}")
        self.assertIn("nested too deeply", bad_deep.stderr)
        self.assertFalse((deep / "deep.gguf").exists())

        huge = work / "huge-done"
        huge.mkdir()
        for said in ("4294967298", "99999999999999999999999"):
            with self.subTest(done=said):
                record = huge / "x.gguf.partial.json"
                record.write_text('{"out": "%s", "done": %s}' % (huge / "x.gguf", said))
                asked = subprocess.run([str(self.joiner), "--done", str(record), str(huge / "x.gguf")],
                                       text=True, capture_output=True, timeout=10)
                self.assertGreater(asked.returncode, 0, asked.stdout)
                self.assertIn("partial.json", asked.stderr)

    def test_disk_space_precheck_and_curl_write_error(self):
        self.env["DS4_HF_CMD"] = str(self.bin / "no-hf")
        curl_log = self.root / "curl_args_space"
        self.env["CURL_ARGS_LOG"] = str(curl_log)
        self.env["DS4_DOWNLOAD_FREE_BYTES"] = "1"
        low_single = self.run_download("ds41f-q2", ok=False)
        self.assertIn("Not enough free disk space", low_single)
        self.assertFalse(curl_log.exists())
        self.assertFalse((self.out / (Q2 + ".part")).exists())

        shard1_size = len(payload(MUSE_SHARDS[0]))
        self.env["DS4_DOWNLOAD_FREE_BYTES"] = str(shard1_size)
        low_sharded = self.run_download("muse-spark-iq2xxs", ok=False)
        self.assertIn("Not enough free disk space", low_sharded)
        self.assertFalse(curl_log.exists())

        del self.env["DS4_DOWNLOAD_FREE_BYTES"]
        self.env["FAIL_CURL_RC"] = "23"
        write_err = self.run_download("ds41f-q2", ok=False)
        self.assertIn("The disk filled while writing", write_err)
        self.assertIn("curl exit 23", write_err)
        del self.env["FAIL_CURL_RC"]
        del self.env["CURL_ARGS_LOG"]

        self.out.mkdir(exist_ok=True)
        (self.out / HY4).write_bytes(b"done")
        stale = self.out / (HY4 + ".partial.json")
        stale.write_text('{"done":2}')
        out_stale = self.run_download("hy4-flash-q4km")
        self.assertIn("Already downloaded", out_stale)
        self.assertFalse(stale.exists())


if __name__ == "__main__":
    unittest.main()
