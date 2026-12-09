# Application guide: Arabic–English code-switching analyzer

This guide documents the project's three model approaches and defines the expected scope for an application or documentation-grounded RAG assistant. The repository includes a Colab/Gradio application notebook with model inference and a documentation-grounded RAG assistant. The application runs only after its notebook is started in Colab with Drive access; it is not a permanently hosted website.

## What the analyzer does

The project explores Arabic–English code-switching through token-level language identification and tweet-level sentiment classification. The approaches are not interchangeable. Model 1 predicts language for each token. Model 2 predicts sentiment for a tweet. Model 3 shares a MARBERTv2 encoder between a token-labeling head and a tweet-classification head, so it can produce both outputs for data in its supported schema.

## Model reference

### Model 1: scratch Transformer for language identification

Model 1 is a PyTorch Transformer encoder/tagger implemented from scratch. It predicts one of three mapped tags for each input token: `Arabic`, `English`, or `other`. In the source annotation mapping, Arabizi and Arabic-script tokens map to `Arabic`; French, shared, and other categories map to `other`. A selected character-feature variant achieved token-level test macro-F1 0.8385 and accuracy 0.8781 on the held-out split of the manually word-annotated Arabizi corpus.

This model does not predict sentiment. Its notebook inference function splits input on whitespace, truncates to the configured maximum sequence length, applies the selected token mapping, and returns each token with its predicted tag. Input should be a whitespace-separated utterance. Punctuation attached to a token may affect tokenization and predictions.

### Model 2: MARBERTv2 sentiment classifier

Model 2 fine-tunes `UBC-NLP/MARBERTv2` for three-way tweet sentiment: `Negative`, `Neutral`, or `Positive`. It uses MARBERTv2's own tokenizer and predicts a single label for a tweet. Its held-out test macro-F1 was 0.8381 and accuracy was 0.8473 on the notebook-created stratified test partition from ArSAS.

This model does not predict token-level language labels or normalized text. Inputs are truncated at 128 subword tokens in the notebook. The inference function returns the predicted sentiment, confidence, and class probabilities. Confidence is a model output, not a calibrated guarantee.

### Model 3: multitask MARBERTv2

Model 3 fine-tunes one pretrained MARBERTv2 encoder and attaches two heads: token-level LID and tweet-level sentiment. LID classes are `ARABIC`, `ENGLISH`, and `ARABIZI`; sentiment classes are `negative`, `neutral`, and `positive`. The notebook aligns subword positions to the provided word sequence using tokenizer word IDs. Normalization, when enabled in the selected variant, affects the sentiment text input; LID remains aligned to the original tokens.

On the selected normalization-only ablation, the notebook reports test macro-F1 of 1.000 for LID and 1.000 for sentiment. These figures are measured on a generated team sample accepted by the instructor. The sample is not human-collected. The figures do not establish natural-domain performance, and there is no claim of independent annotator agreement.

The model expects annotated/pre-tokenized input, including a token sequence and corresponding language tags for evaluation or training. Inference of new raw text requires consistent tokenization and construction of the same model inputs. Do not treat the code as a general-purpose raw-text web service without adapting and testing its preprocessing.

## Result interpretation

Model scores belong to separate datasets and tasks. Model 1's token macro-F1 cannot be compared numerically with Model 2's sentence macro-F1. Model 3's LID score can be discussed alongside Model 1 only with the dataset and label-map difference made explicit. Model 3 sentiment can be discussed alongside Model 2 only with the dataset difference made explicit. The near-perfect Model 3 scores describe the constructed sample only.

## Checkpoint access

Checkpoints are in Google Drive folders and may require account access. The IDs below are folder IDs, not public download links.

- Model 1: `1xdvkQJiGx3VymHEZug98h9KlBXw2iD_1`
- Model 2: `1HtnU8o_HCcw4RLhxzSorrUQPFHhOw4a0`
- Model 3: `1SSBlUG5I84EW7lXSSCCkePHn7nMlIJYI`

Load each checkpoint using the corresponding notebook's code. Model 1 needs its vocabulary and model state. Model 2 needs the saved Hugging Face model and tokenizer files. Model 3 needs its selected state dictionary, metadata, and compatible tokenizer setup.

## Running the notebooks

Run the executed notebooks from top to bottom in a Python notebook environment with the required packages and network access. The notebooks set seed 42. Model 1 downloads its public annotation corpus. Model 2 loads ArSAS and downloads the MARBERTv2 checkpoint. Model 3 requires uploading the team CSV with the documented fields: `id`, `text`, `tokens_json`, `language_tags_json`, `normalized_text`, and `sentiment`.

GPU execution is supported and speeds fine-tuning. CPU execution may take substantially longer. The exact package versions are installed or selected in notebook setup cells; differences in library versions and hardware can change runtime or numerical results.

## Ablations and robustness

The Model 3 notebook runs three variants: baseline, normalization only, and character-feature only. It does not run the fourth combination with both normalization and character features. Model 1 also compares variants involving character features and token normalization. These ablations test specific preprocessing/model choices.

The assignment's robustness extension is implemented in `research_bonus/robustness/robustness_study.ipynb`. It applies the MUSE English-Arabic bilingual lexicon to eligible Arabic-labeled tokens at controlled rates on the fixed Model 1 test split, changes the gold label for each replaced token, and reports realized switching rates, accuracy, and macro-F1. The submitted executed notebook includes the measured chart, and the exported metrics are in `research_bonus/robustness/robustness_results.csv`. All perturbed examples are synthetic.

## Application and RAG behavior

The Gradio application in `notebooks/Option1_Interactive_App_RAG.ipynb` lets users select an available model/task, enter text, and view predictions. It loads the three actual Drive checkpoints, reports errors for missing checkpoints, and never substitutes fixed example outputs. It also provides a documentation RAG tab that shows retrieved sources and passages, with an abstention when retrieval confidence is insufficient.

The app RAG retrieves from the documentation corpus in its notebook, generates answers with local FLAN-T5-small when available, and includes citations to retrieved passages; it falls back to an extractive answer if generation cannot load. It must not invent download links, claim a permanently hosted app exists, imply Model 1 predicts sentiment, imply Model 2 performs LID, describe the Model 3 sample as human-collected, claim independent annotator agreement, or report robustness results before the study is run.

Example questions the RAG system should answer include:

- Which model identifies language at token level?
- Does MARBERTv2 Model 2 also perform sentiment and language identification?
- What does the `other` label mean in Model 1?
- How do I interpret Model 3's perfect scores?
- What files or account access do I need to load a checkpoint?
- Was the controlled translation-swap robustness bonus completed?
- Can the notebook outputs be compared as if they used the same dataset and metric?

## Limitations

The models reflect the data and label mappings used in their notebooks. The Arabizi corpus mapping merges source categories. ArSAS's train/validation/test partitions are created from one labeled pool, not official held-out partitions. The team sample is generated, and its near-perfect metrics cannot establish real-world performance or annotator reliability. Arabizi spellings and dialects vary, so inputs outside the training distribution may be mislabeled. The sentiment classifier is not a toxicity detector. Model confidence should not be treated as calibrated certainty. Validate on representative, independently labeled data before any use beyond coursework.

## Sources

- [Arabizi word-annotated corpus](https://github.com/HaifaCLG/Arabizi)
- [ArSAS dataset](https://huggingface.co/datasets/Qanadil/ArSAS_An_Arabic_Speech-Act_and_Sentiment_Corpus_of_Tweets)
- [ArSAS paper](http://lrec-conf.org/workshops/lrec2018/W30/pdf/22_W30.pdf)
- [MARBERTv2 model card](https://huggingface.co/UBC-NLP/MARBERTv2)
- [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/index)
