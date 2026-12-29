from glob import glob

from setuptools import setup

setup(
    name="humanoid_sim",
    version="0.1.0",
    packages=["humanoid_sim"],
    data_files=[("share/ament_index/resource_index/packages", ["resource/humanoid_sim"]), ("share/humanoid_sim", ["package.xml"]), ("share/humanoid_sim/launch", glob("launch/*.py"))],
    install_requires=["setuptools"],
    entry_points={"console_scripts": ["world_sim = humanoid_sim.world_sim:main", "evaluator = humanoid_sim.evaluator:main", "relay = humanoid_sim.relay:main",
                                      "walker = humanoid_sim.walker:main", "operator = humanoid_sim.operator:main"]},
)
