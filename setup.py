import setuptools

install_requires = [
    "graphviz>=0.20.1",
    "pytest",
    "litellm==1.75.0",
    "aiohttp>=3.9,<3.13",
    "black",
    "scikit-learn",
    "tensorboardX",
    "tensorboard",
    "pyyaml",
    "nest-asyncio>=1.6.0",
]

# Optional dependencies for external trainers in trace_bench/trainers/.
# Install a group with: pip install trace-bench[<key>]
# Install everything:   pip install trace-bench[all-external]
extras_require: dict = {
    # Native document scoring. Model weights and the source checkout are lazy.
    "dea": [
        "requests>=2.32,<3", "python-dotenv", "beautifulsoup4", "regex", "tqdm",
        "rouge-score>=0.1.2", "langchain-community>=0.3.20,<0.4",
        "langchain-openai>=0.3.10,<0.4", "TexSoup", "bibtexparser<2",
    ],
    "hf-embeddings": ["sentence-transformers>=3,<6", "transformers<5", "einops"],
    # Generic architectures (trace_bench/architectures/): the LangGraph pattern.
    "architectures": ["langgraph>=0.2"],

    # External trainers (trace_bench/trainers/)
    # "skeleton": ["skeleton-lib>=x.y"],  # template — replace with real packages

    # HuggingFace QA benchmark suite (benchmarks/hf_qa/)
    "hf": ["datasets>=2.0"],

    # External trainer adapters (trace_bench/trainers/)
    "dspy": ["dspy-ai>=2.0"],

    # Harbor CLI / Terminal-Bench 2.0 adapter.
    # Harbor 0.6.x currently requires Python >=3.12. Keep this optional and
    # guarded so core Trace-Bench installs remain stable on older Python.
    "terminal-bench": ["harbor[daytona]>=0.6.0; python_version >= '3.12'"],
}
extras_require["all-external"] = sorted(
    {pkg for pkgs in extras_require.values() for pkg in pkgs}
)

setuptools.setup(
    name="trace-bench",
    version="0.4.0",
    author="Trace Team",
    author_email="chinganc0@gmail.com, aimingnie@gmail.com, adith387@gmail",
    url="https://github.com/AgentOpt/Trace-Bench",
    license="MIT",
    description="Benchmarking framework for AI optimization algorithms built on OpenTrace",
    long_description=open("README.md", encoding="utf8").read(),
    long_description_content_type="text/markdown",
    packages=setuptools.find_namespace_packages(
        include=["trace_bench", "trace_bench.*", "benchmarks.hf_qa", "benchmarks.hf_qa.agents",
                 "benchmarks.LLM4AD", "benchmarks.LLM4AD.benchmark_tasks", "benchmarks.LLM4AD.benchmark_tasks.*"],
        exclude=["*.__pycache__", "*.tests", "*.tests.*"],
    ),
    package_data={
        "trace_bench.examples.rag_research_team": ["cases.json"],
        "benchmarks.hf_qa": ["hf_tasks.yaml"],
        "benchmarks.LLM4AD.benchmark_tasks": ["index.json", "*/paras.yaml"],
    },
    install_requires=install_requires,
    extras_require=extras_require,
    python_requires=">=3.9",
    entry_points={
        "console_scripts": [
            "trace-bench=trace_bench.cli:main",
        ]
    },
)
