# Build exllamav3's CPU MoE kernel units (upstream flags: -Ofast, per-function target attributes) + exl3_bench.cpp
# as one torch extension into $FMT_OUT/build_exl3. Usage: python -I exl3_build.py <exllamav3 checkout>
import glob, os, sys
from torch.utils import cpp_extension

src = os.path.join(os.path.abspath(sys.argv[1]), "exllamav3", "exllamav3_ext", "cpu")
here = os.path.dirname(os.path.abspath(__file__))
files = sorted(f for f in glob.glob(os.path.join(src, "*.cpp")) if not f.endswith("moe_mul1_bench.cpp"))
files.append(os.path.join(src, "moe_mul1_bench.cpp"))
files.append(os.path.join(here, "exl3_bench.cpp"))
mod = cpp_extension.load(name="exl3_cpu_bench", sources=files, extra_cflags=["-Ofast", f"-I{src}"],
                         build_directory=os.path.join(os.environ["FMT_OUT"], "build_exl3"), verbose=False)
print("built", mod.__file__, mod.tiers())
