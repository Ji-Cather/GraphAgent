# GAG: LLM-Based Multi-Agent Systems are Scalable Graph Generative Models
GAG is a generative framework that leverages the power of Large Language Models (LLMs) to simulate human behavior and generate dynamic, text-attributed social graphs. Designed for use in **online social media, e-commerce, and paper-creation** simulation scenarios.
![alt text](image.png)

## Key Features
1. Human Behavior Simulation: Leveraging inductive knowledge from large language models (LLMs), GraphAgent simulates human behavior effectively.
2. The framework demonstrates the authenticity of LLM-based simulations by comparing generated graphs with real-world graphs through structural alignment and textual feature alignment. 
3.  GraphAgent evaluates the transductive knowledge of LLMs in generating dynamic, text-attributed graphs. By comparing its capabilities to existing graph generation methods for graph expansion task.


## Reproduce Tables 2 and 11

We corrected the CiteSeer test set. The training and validation splits and the
Cora dataset are unchanged. In the reference run with seed 0, GAG ranks first
on CiteSeer by GEM, 9.12% above GN before display rounding.

The [evaluation guide](LLMGraph/baselines/readme.md) covers both datasets,
the corrected metrics and the [reference results](LLMGraph/baselines/reference).
With Python 3.9 and a C++11 compiler, run the following from the repository
root. The evaluation uses saved predictions and requires no API key.

```sh
python -m pip install -r LLMGraph/baselines/requirements-eval.txt
python -m unittest LLMGraph.baselines.test_expansion
python LLMGraph/baselines/eval_pred_graphs.py
```

## GraphAgent Framework
Before we begin, please set your api key in "LLMGraph\llms\default_model_configs.json", and format it like:

You must prepare prepare api key for model config name you want to build agents with in the config.yaml file.
And You should also prepare api key for config_name == "default".

```json
\[
    // GPT api key
    {
        "model_type": "openai_chat",
        "config_name": "gpt-3.5-turbo-0125",
        "model_name": "gpt-3.5-turbo-0125",
        "api_key": "sk-*",
        "generate_args": {
            "max_tokens": 2000,
            "temperature": 0.8
        }
},
    // VLLM Server api key
 {
        "config_name": "llama3",
        "model_type": "openai_chat",
        "model_name": "llama3-70B",
        "api_key": "vllm_api",
        "client_args": {
            "base_url": "http://127.0.0.1:8000/v1"
        },
        "generate_args": {
            "temperature": 0.9,
            "max_tokens": 2000
        }
    }

\]
```

create a virtual environment for LLMGraph
```cmd
    conda create --name LLMGraph python=3.9
    conda activate LLMGraph
```

pip install agentscope\[distributed\] v0.0.4 from https://github.com/modelscope/agentscope/
```cmd
    git clone https://github.com/modelscope/agentscope/
    git reset --hard 1c993f9
    # From source
    pip install -e .[distribute]
```

Then create the experiment, and install the required packages:
    ```
    pip install -i "requirements.txt"
    ```

### Citeseer vLLM example configuration

`fast_vllm_445_test/config.yaml` uses `llama3` for both the article manager
and article agents. This name resolves in `LLMGraph/llms/default_model_configs.json`
to the OpenAI-compatible vLLM endpoint `http://127.0.0.1:8000/v1` and served
model name `llama3-70B`. Configure the endpoint for your server, and serve the
intended Llama 3 70B checkpoint with `--served-model-name llama3-70B` (or update
both names together). Use `MODEL=llama` for its prompt templates.

These are example configuration declarations. They do not identify weights
actually served, or verify the model used in historical paper experiments;
that requires server launch arguments/checkpoint identity and run logs.
The `default` GPT configuration is separate and is used by the optional
user-input configuration assistant, not this example (`use_agent_config: false`).
No LLM requests are made by the offline checks in [FIX_BUG.md](FIX_BUG.md).

### Data preparation
please refer to https://modelscope.cn/datasets/cather111/GAG_data

for downloading the data, you can run:
```
git clone https://modelscope.cn/datasets/cather111/GAG_data.git
```


### Build Network Demo
```cmd
    export PYTHONPATH=./
    
    # use llama prompt templates
    export MODEL=llama

    # Or, use gpt prompt templates
    export MODEL=gpt
```

#### Run Simulation Experiments with a Single Port

This is the default method for running simulation experiments and is particularly well-suited for debugging purpose, but relatively slow.

- To start building social network in LLMGraph, you should first specify the dir of data and the config name, and then simply run by
    ```cmd
    python main.py --task tweets --config "small" --build --launcher_save_path "LLMGraph/llms/launcher_info_none.json" # build from synthetic tweet data
    
    # follow/action/friend networks
    python evaluate/social/main.py
    ```

- To start building movie rating network in LLMGraph, you should first specify the dir of data and the config name, and then simply run by
    ```cmd
    python main.py --task movielens --config "small" --build --launcher_save_path "LLMGraph/llms/launcher_info_none.json" # build from synthetic tweet data
    
    # movie rating/user projection networks
    python evaluate/movie/main.py
    ```

- To start building citation network in LLMGraph, you should first specify the dir of data and the config name, and then simply run by
    ```cmd
    python main.py --task citeseer --config "small" --build --launcher_save_path "LLMGraph/llms/launcher_info_none.json"  # build from synthetic tweet data
    
    # citation networks and etc.
    python evaluate/article/main.py
    ```


#### Run Simulation Experiments in Parallel

- First start launcher in one terminal
    ```cmd
    python start_launchers.py --launcher_save_path "LLMGraph/llms/launcher_info.json"
    ```

- Then run the following commands in another terminal
    ```cmd
    python main.py --task tweets --config "small" --build --launcher_save_path "LLMGraph/llms/launcher_info.json"  # build from synthetic tweet data
    ```



### An Illustration Vedio of Tweet Networks
visualization/social_network.mp4
<video width="640" height="480" controls>
  <source src="LLMGraph/experiments" type="video/mp4">
</video>

### Experiments
To run the experiments with parallel ports, refer to:
LLMGraph/experiments

### Build networks from user input only
Setting up a simulation environment from a prompt can be an efficient and straightforward way to get started, you can simply run:
```cmd
python main.py --user_input "I want to simulate authors interaction with papers. I want to generate a highly-clustered citation network with high average degree, with many well-known authors."  --build

python main.py --user_input "I want to simulate users interaction with movies. I want to generate a highly-clustered movie rating network with high average degree."  --build

python main.py --user_input "I want to simulate users interaction in tweet patform. I want to generate a highly-clustered online social networks  with high average degree."  --build

```


## Latest News
- 2025.03 GAG has been accepted to ACL-2025(findings).
- 2025.05 We extend GAG and develop GAG-general for general graph generation.
Furthermore, we propose GDGB to evaluate the quality of synthesized DyTAGs. 
    - For details, please refer to paper link: https://arxiv.org/pdf/2507.03267.
    - For implementation, please refer to the GDGB repository: https://github.com/Lucas-PJ/GDGB-ALGO.

## Citation
```bibtex
@inproceedings{ji-etal-2025-llm,
    title = "{LLM}-Based Multi-Agent Systems are Scalable Graph Generative Models",
    author = "Ji, Jiarui  and
      Lei, Runlin  and
      Bi, Jialing  and
      Wei, Zhewei  and
      Chen, Xu  and
      Lin, Yankai  and
      Pan, Xuchen  and
      Li, Yaliang  and
      Ding, Bolin",
    editor = "Che, Wanxiang  and
      Nabende, Joyce  and
      Shutova, Ekaterina  and
      Pilehvar, Mohammad Taher",
    booktitle = "Findings of the Association for Computational Linguistics: ACL 2025",
    month = jul,
    year = "2025",
    address = "Vienna, Austria",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.findings-acl.78/",
    doi = "10.18653/v1/2025.findings-acl.78",
    pages = "1492--1523",
    ISBN = "979-8-89176-256-5",
}
```