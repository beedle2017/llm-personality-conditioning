# llm-personality-conditioning
CS7650 project - Evaluates methods to induce personality in LLMs - prompting, activation steering and output rewriting on the BehaviorBench dataset. 

### Project structure

-  artifacts/ - Stores evaluation results in csv format in its subfolders. Also saves trained steering vectors
- data/
  - behaviorbench - contains the modified BehaviorBench dataset used for evaluation
  - agents/ - config for multi-agent experiments
  - pairs/ - contains external LLM generated data for steering experiments
- notebooks/ - used for learning steering vectors and evaluation of methods
- scripts/ - Used for generating experimental CSV results
- src/ - helper Python functions