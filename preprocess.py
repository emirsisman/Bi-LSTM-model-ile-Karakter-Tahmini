import random

def corrupt_word(word):

    if len(word) <= 1:
        return word

    # random char index
    idx = random.randint(0, len(word)-1)

    word_list = list(word)

    word_list[idx] = "_"

    return "".join(word_list)

def corrupt_sentence(sentence):

    words = sentence.split()

    corrupted_words = [corrupt_word(w) for w in words]

    return " ".join(corrupted_words)

def generate_dataset(input_file):

    dataset = []

    with open(input_file, "r", encoding="utf8") as f:
        lines = f.readlines()

    for line in lines:

        line = line.strip()

        if len(line) == 0:
            continue

        corrupted = corrupt_sentence(line)


        with open("dataset/boun_source_train.txt","+a",encoding="utf8") as f:
            f.write(corrupted)
            f.write("\n")


TARGET_PATH ="dataset/boun_target_train.txt"
if __name__ == "__main__":
    generate_dataset(TARGET_PATH)