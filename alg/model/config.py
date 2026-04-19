"""Hyperparameters and paths for Meta-PMS / CoT KD (7B)."""


class Config:
    STUDENT_MODEL_PATH = "STUDENT_MODEL_PATH"
    DATA_PATH = "DATA_PATH"
    OUTPUT_DIR = "OUTPUT_DIR"
    sentence_bert_path = "sentence_bert_path"

    NUM_PERSPECTIVES = 8
    HIDDEN_DIM = 1024
    MAX_SEQ_LEN = 9216

    BATCH_SIZE = 1
    LEARNING_RATE_STUDENT = 5e-6
    LEARNING_RATE_META = 1e-4
    EPOCHS = 5

    CALIBRATE_PERIOD = 25
    TOP_K = 2
    MCC_LAMBDA = 0.2
    TEMP_START = 2.0
    TEMP_END = 0.5

    INITIAL_BIAS = [0.0] * 8
