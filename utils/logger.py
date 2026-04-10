import csv
import os

class Logger:
    def __init__(self, filename="training_log.csv"):
        self.filename = filename

        # create file with header
        with open(self.filename, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["episode", "reward"])

    def log(self, episode, reward):
        with open(self.filename, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([episode, reward])