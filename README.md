# Group 16: Batch Inference Expert Load Balance Code Documentation

All code for our project can be found in Group_16_Batch_Inference_Expert_Load_Balance.ipynb

The code is meant to be run self-contained in a Google Colab notebook using the High-RAM A100 GPU Python runtime - this has not been tested on any other platform.

## Installation 

The `requirements.txt` file contains the list of all python packages in the colab notebook's Python environment, however, only the `ortools` Python package needs to be installed.

## Calculating and Storing Metrics

The `RoutingMetrics` and `MetricsStore` class are used to store timing metrics for several parts of the routing process. The former is called by the routing function to store the different metrics, while the latter acts as a global store with getter methods to access various representations of the metrics (i.e. summary of the total run, summary by prefill/decode step, summary by layer) and a print function.

## Helper Functions

`compute_cv` calculates the coefficient of variation (described in the report), which is used as our measure of load balance

`scaled_compression` is our form of balancing expert capacities (described in the report)

## Routing Functions

`mcf_routing` is the main routing function, which takes in the router logits and several hyperparameters, outputting the final token-expert assignments.

`moe_forward_with_mcf` is the main forward pass function, which is attached to each layer's MoE block in the model. It takes in the hidden states and outputs hidden states after determining routing assignments and computing the outputs of each expert. 

`forward_og_timed_with_metrics` is the original forward pass in the function, using top-k routing, but with metrics collection - used to set latency baselines.

`patch_qwen3_moe_with_mcf_topp` is the function which attaches the modified forward function to the model. Other than hyperparameters, it takes in an additional argument, "method" which can either be "og", "og_printing", and "mcf_topp". "og" sets the forward function to the original, unmodified forward function that doesn't collect metrics. "og_printing" sets the forward function to be `forward_og_timed_with_metrics`. "mcf_topp" sets the forward function to be `moe_forward_with_mcf`

## Evaluation

The `EvalConfig` and `TrialResults` data classes store the configuration and the latency and accuracy results for each evaluation run respectively. Note that all modifications to hyperparameters or forward pass being used can be done by changing arguments in the `EvalConfig` class instance.

The `MMLUWithMCFMetrics` class contains all the functions necessary to run and graph evaluations of latency and accuracy by testing the model (modified or not) against the MMLU benchmark. The main thing to note is that it takes in a "trials" argument, which you can set to get multiple runs of specific configurations.

`compare_configs` takes in a list of results (each of which is returned from `MMLUWithMCFMetrics.get_results`) and creates a plot comparing the metrics for each result. This is used in hyperparameter tuning.

## Usage

Finally, example usage of the evaluation code is seen below:

```python
# Create config
config = EvalConfig(
    top_p=0.4,
    compression_c=0.15,
    num_extra_experts=4,
    drop_penalty=10.0,
    method="mcf_topp",
    batch_size=20,
    max_new_tokens=64,
    num_trials=5,
    model_name="Qwen3-MoE + MCF"
)

# Create evaluator
evaluator = MMLUWithMCFMetrics(
    model=model,
    tokenizer=tokenizer,
    metrics_store=METRICS,
    patch_function=patch_qwen3_moe_with_mcf_topp,
    config=config
)

# Run evaluation
evaluator.run_all_trials(verbose=False, show_errors=True)

# Plot results
evaluator.plot_results(save_path="mmlu_eval_results.png")

# Save results
evaluator.save_results("mmlu_eval_results.json")

# Compare multiple configs
results_list = []

for extra in [4, 8, 16]:
    config = EvalConfig(num_extra_experts=extra, num_trials=3)
    eval = MMLUWithMCFMetrics(model, tokenizer, METRICS, patch_qwen3_moe_with_mcf_topp, config)
    eval.run_all_trials()
    results_list.append(eval.get_results())

compare_configs(results_list, save_path="config_comparison.png")
```

**Note, the EvalConfig takes in the "method" parameter, which mentioned earlier, can be set to "og_printing" to run the original forward pass modified to store timing metrics.**



## Archived Code

`do_inference_with_metrics` was used initially to get several metrics (excluding accuracy) of our routing function. We are including this since Figure **10** in our report is a screenshot from the output of one of the executions of this function. The last code block contains an example run of this function. 

