# Arabic–English code-switching analyzer

This project implements Option 1 of the NLP final project: word-level language identification (LID) for Arabic–English mixed text, Arabic sentiment classification, and a shared-encoder multitask experiment. Core training notebooks and trained checkpoints remain in the three Google Drive folders listed below. This repository includes the interactive Colab app/RAG notebook, a reproducible robustness-study notebook, and application documentation.

## Project scope and task mapping

The system addresses two related but distinct evaluation tasks. LID predicts a label for each token. Sentiment predicts one label for a whole tweet. These tasks use different datasets, label inventories, splits, and metrics, so their scores are not directly comparable. The multitask experiment jointly predicts both outputs on a third team sample.

| Approach | Task and data | Held-out test result |
| --- | --- | --- |
| Model 1: PyTorch Transformer implemented from scratch | Token-level LID on a public manually word-annotated Arabizi corpus. The selected character-feature variant maps Arabizi and Arabic script to `Arabic`, English to `English`, and French/shared/other to `other`. | Token macro-F1 **0.8385**; token accuracy 0.8781. |
| Model 2: fine-tuned MARBERTv2 | Tweet-level three-class sentiment on ArSAS; the notebook creates fixed-seed, stratified 70/15/15 train/validation/test partitions from its single labeled split. | Sentiment macro-F1 **0.8381**; accuracy 0.8473. |
| Model 3: shared-encoder multitask MARBERTv2 | Token LID (`ARABIC`, `ENGLISH`, `ARABIZI`) and tweet sentiment (`negative`, `neutral`, `positive`) on the team sample. It has two task heads and three controlled variants. | The selected normalization-only variant reports test macro-F1 1.000 for LID and 1.000 for sentiment. These scores are from generated sample data and are not estimates of performance on human-collected social media. |

Model 1 is a scratch-built Transformer sequence tagger for LID only. Its implementation includes attention, multi-head attention, encoder components, and masking in PyTorch rather than `nn.Transformer` components. It does not predict sentiment. Model 2 is MARBERTv2 with a sentiment classification head only; it does not perform token-level LID. Model 3 fine-tunes a pretrained MARBERTv2 encoder with separate token-labeling and sentence-classification heads; it is not trained from random initialization. Therefore the comparison is task-specific: compare Models 1 and 3 only on LID with the caveat that their datasets and tag inventories differ; compare Models 2 and 3 only on sentiment with the caveat that their datasets differ. Do not rank the three by one shared score.

The team sample was generated, not human-collected. Its use was accepted by the instructor. That approval does not establish independent annotator agreement; no inter-annotator agreement is claimed. The near-perfect Model 3 results likely reflect the constructed sample and should not be presented as evidence of generalization to naturally occurring mixed-language posts.

## Data, preprocessing, and evaluation

Model 1 loads the public Arabizi word-annotated corpus and groups tokens by utterance. It uses an 80/10/10 train/validation/test split with seed 42. The selected architecture uses a 96-dimensional word embedding, 24-dimensional character embeddings, a 128-dimensional Transformer representation, four attention heads, two layers, a 256-dimensional feed-forward layer, and dropout 0.15. AdamW uses a learning rate of 3e-4; training runs for up to eight epochs with early stopping. The notebook compares a baseline to character-feature and normalization variants, selects by validation macro-F1, and reports the test set only after selection. Its test report includes per-class scores and analysis by script and proximity to language switches.

Model 2 uses the Hugging Face tokenizer paired with `UBC-NLP/MARBERTv2`, with a maximum length of 128 subwords. It trains for up to four epochs using AdamW at 2e-5 and validation macro-F1-based early stopping. Labels are negative, neutral, and positive. MARBERTv2 uses subword tokenization, so a written word can map to multiple model pieces; this classifier pools the sequence into one tweet-level prediction. The dataset's published Hugging Face version contains one labeled split, so its held-out partitions are reproducible notebook-created splits rather than official dataset test partitions.

Model 3 validates token/tag alignment and supported labels, groups identical normalized texts so duplicates do not cross data partitions, and splits into train/validation/test sets. Its fast experiment compares three variants: baseline (no normalization, no character features), normalization only, and character features only. The fourth factorial combination (both normalization and character features) is not run. LID stays aligned with the original tokens; normalization changes the sentiment input. The tokenizer's `word_ids` mapping aligns subwords to word-level labels. The run is capped at two epochs per variant. On this constructed sample, normalization-only yielded LID macro-F1 1.000 and sentiment macro-F1 1.000; character-features-only yielded 0.2766 and 0.1756 respectively on test. Treat these as sample-specific measurements, not deployment performance.

The notebooks explore data distributions, inspect duplicates and label alignment where relevant, record loss histories, and produce test metrics, confusion matrices or error examples. Results depend on external model and dataset availability, library versions, and runtime hardware.

## Checkpoints

The trained checkpoint folders are stored in Google Drive and require access to the corresponding account. Download or mount them before inference. These identifiers are Drive folder IDs, not public links:

- Model 1 scratch LID: `1xdvkQJiGx3VymHEZug98h9KlBXw2iD_1`
- Model 2 MARBERTv2 sentiment: `1HtnU8o_HCcw4RLhxzSorrUQPFHhOw4a0`
- Model 3 multitask: `1SSBlUG5I84EW7lXSSCCkePHn7nMlIJYI`

Model 1 stores PyTorch state and vocabulary artifacts. Model 2 saves the Hugging Face model and tokenizer, training history, metrics, and test predictions. Model 3 saves its selected state dictionary and metadata along with ablation results and training histories. Follow each notebook's inference cells for the exact loading code and expected preprocessing.

## Setup and reproduction

The notebooks were executed in a notebook runtime and install dependencies in their own setup cells. Use Python 3.10 or later with PyTorch, Transformers, Hugging Face Hub, pandas, NumPy, scikit-learn, Matplotlib, seaborn, and the notebook-specific helpers. A CUDA GPU speeds training but is not required; CPU runs may be slow. Model downloads require network access. Model 3 also requires the team CSV upload.

1. Open the notebooks in order: `model1_scratch.ipynb`, `model2_finetuned.ipynb`, and `model3_multitask_fast.ipynb`.
2. Run each notebook from top to bottom. The notebooks set random seeds to 42. Model 2 fetches ArSAS and its pretrained checkpoint. Model 1 downloads the annotated corpus. Model 3 prompts for the team CSV.
3. Keep train/validation/test separation intact. Do not use test results to select hyperparameters or checkpoints.
4. To load saved checkpoints, mount or download the Drive folders above and pass their local paths to the corresponding notebook inference functions.

No `requirements.txt` or fully standalone local command-line entry point is included in the supplied notebook set. Re-running against newer dependency versions may change results; record exact versions and runtime details for a formal reproduction.

## Bonus components and their scope

### Interactive application and documentation-based RAG

[`notebooks/Option1_Interactive_App_RAG.ipynb`](notebooks/Option1_Interactive_App_RAG.ipynb) provides a Colab/Gradio interface that loads the trained checkpoints from the three Drive folders. It accepts text, runs the supported model/task combination, displays outputs, and includes a documentation-grounded RAG assistant with retrieved snippets, citations, and an abstention path. The notebook uses a small local FLAN-T5 generator with an extractive fallback. Run it in Colab with Drive access and a GPU runtime; its shared Gradio URL lasts only while the Colab session is running.

The models have different task capabilities. Model 1 performs token-level LID, Model 2 performs sentiment only, and Model 3 performs both. The interface prevents unsupported task/model combinations and labels their different tag inventories. It does not present fabricated predictions.

### Research bonus: robustness

[`research_bonus/robustness/robustness_study.ipynb`](research_bonus/robustness/robustness_study.ipynb) defines a controlled translation-swap test on the fixed Model 1 test split. It uses the public MUSE English-Arabic bilingual lexicon, swaps eligible Arabic-labeled tokens at requested rates from 0% to 50%, updates gold labels, reports token accuracy and macro-F1, and saves a degradation plot and CSV. The notebook checks lexicon coverage and stops rather than fabricating metrics if the vocabulary match is insufficient. The experiment is implemented but has not yet been executed in Colab, so no robustness scores are claimed here.

### Dataset release status

The instructor-approved team sample is used for Model 3. The sample was generated, and no independent annotation rounds or inter-annotator agreement score are included. The repository does not claim a human-annotated dataset release or fabricate an agreement statistic. The research bonus only requires one or more of its listed extensions; this project implements the robustness study.

## Limitations and responsible use

The LID corpus combines several original annotation categories into three broad classes, which loses distinctions such as French and shared words. The Arabizi and dialect conventions in training may not cover other regions, spelling styles, named entities, or platforms. ArSAS is tweet data and has class imbalance; the positive class has fewer examples than negative and neutral. The Model 2 held-out split is created from one dataset partition rather than an official test set. The Model 3 sample is generated and yields near-perfect scores, so those metrics do not support claims about human annotation quality or real-world performance. None of these models should be used for consequential decisions without validation on representative, independently labeled data.

AI assistance used during development or writing must be disclosed in the submitted report and repository in accordance with the course integrity rules. The team is responsible for reviewing the code, results, sources, and any AI-assisted output and for being able to explain the work.

## Sources

- Assignment brief: `/home/ubuntu/upload/pasted_file_WDGWoz_NLP_Final_Project.pdf` (local course file).
- Arabizi word annotations: [HaifaCLG Arabizi corpus](https://github.com/HaifaCLG/Arabizi).
- ArSAS dataset: [Qanadil/ArSAS on Hugging Face](https://huggingface.co/datasets/Qanadil/ArSAS_An_Arabic_Speech-Act_and_Sentiment_Corpus_of_Tweets).
- ArSAS paper: [Arabic Speech-Act and Sentiment Corpus of Tweets](http://lrec-conf.org/workshops/lrec2018/W30/pdf/22_W30.pdf).
- MARBERTv2 checkpoint and model details: [UBC-NLP/MARBERTv2](https://huggingface.co/UBC-NLP/MARBERTv2).
- Transformers documentation: [Hugging Face Transformers](https://huggingface.co/docs/transformers/index).
