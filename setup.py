from setuptools import setup, find_packages

setup(
    name="customer_support_chatbot",
    version="0.1.0",
    description="A chatbot for customer support that demonstrates adaptation techniques for LLMs",
    author="AI Engineer",
    author_email="ai@example.com",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "peft>=0.4.0",
        "datasets>=2.12.0",
        "gradio>=3.30.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "matplotlib>=3.7.0",
        "scikit-learn>=1.2.0",
        "tqdm>=4.65.0",
        "pyyaml>=6.0",
        "tensorboard>=2.12.0",
        "wandb>=0.15.0",
        "accelerate>=0.20.0",
        "bitsandbytes>=0.40.0",
        "sentencepiece>=0.1.99",
        "protobuf>=3.20.0",
        "evaluate>=0.4.0",
        "adapter-transformers>=3.0.0"
    ],
    python_requires=">=3.8",
    license="MIT",
    entry_points={
        "console_scripts": [
            "chatbot=app:main",
            "chatbot-generate-data=scripts.generate_sample_data:main",
            "chatbot-train=src.training.trainer:main"
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Topic :: Scientific/Engineering :: Artificial Intelligence"
    ]
)
