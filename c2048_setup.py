from setuptools import setup, Extension
import pybind11

# Define the C++ extension module
ext_modules = [
    Extension(
        'c2048',
        ['engine.cpp'],
        include_dirs=[pybind11.get_include()],
        language='c++',
        extra_compile_args=['-O3', '-std=c++14']  # aggressively optimize for speed
    ),
]

setup(
    name='c2048',
    ext_modules=ext_modules,
)