from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext

# No -ffast-math: the planner relies on infinities and exact comparisons.
setup(
    name="serial_batch_C",
    ext_modules=[Pybind11Extension("serial_batch_C", ["bind.cc"], include_dirs=["."],
                                   extra_compile_args=["-O3"])],
    cmdclass={"build_ext": build_ext},
)
