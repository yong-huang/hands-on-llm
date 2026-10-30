"""minigw —— AI 网关学习系列（gateway/ 31 实验）共同生长的自研网关包。

对照 engine/minivll：那边在进程内造推理引擎，这边在进程外造流量网关。
每个实验往包里长一个模块（proxy → providers → registry → auth → ...），
实验目录 NN_xxx 只放驱动脚本、验收代码与文档。
"""

__version__ = "0.1.0"
