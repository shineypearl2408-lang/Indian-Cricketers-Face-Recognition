"""Optional: train from the command line. The website's Admin page does the same thing."""
from utils import training

if __name__ == "__main__":
    training.ensure_dirs()
    training._train_worker()
    print(training.STATE["message"])
