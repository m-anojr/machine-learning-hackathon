# ML Hackathon: Hangman Solver

## Project Overview

This project is a solution for a machine learning hackathon focused on creating an optimal agent to play the game of Hangman.

The approach is a hybrid model that combines a **Hidden Markov Model (HMM)** with **Q-Learning (Reinforcement Learning)**.

1.  **Hidden Markov Model (The "Oracle"):** An HMM is first built based on a large text corpus (`corpus.txt`). This model is not "trained" in a traditional sense; rather, its parameters are manually calculated.
    * **Start Probabilities:** Calculated from the frequency of the first letter of each word in the corpus.
    * **Transition Probabilities:** Calculated from the bigram (letter-to-letter) frequencies within the corpus.
    * This HMM acts as a probabilistic "oracle," providing a ranked list of the most likely letters to guess next, given the current state of the masked word.

2.  **Q-Learning Agent (The "Policy"):** A Reinforcement Learning agent is then trained to learn the *optimal policy* for *using* the HMM's suggestions.
    * **State Space:** The agent's state is a simplified tuple: `(lives_left, binned_blanks_left)`, where the number of blank spaces is binned into 7 categories. This creates a 7x7 state space.
    * **Action Space:** The agent's action is not to pick a specific letter, but to choose *which* of the HMM's top 5 recommendations to follow (i.e., "pick the HMM's 1st best guess," "pick the 2nd best guess," etc.).
    * **Training:** The agent was trained for 150,000 episodes using an epsilon-greedy strategy to explore the state-action space and build its Q-table.

The final solution is an agent that intelligently queries the HMM oracle and makes a strategic decision based on the current game state (lives and blanks remaining) to maximize its win rate.

## Notebook Structure and Execution

The project is contained within a single Jupyter Notebook (`machine-learning-hackathon.ipynb`) divided into three main parts, which must be run sequentially.

### 1. Cell 1: HMM Generation

* **Purpose:** Builds the HMM from the training corpus.
* **Input:** `/kaggle/input/dataset/corpus.txt`
* **Process:**
    * Loads and cleans all words from the corpus.
    * Calculates the start and transition (bigram) probabilities for all letters.
    * Initializes a `MultinomialHMM` from the `hmmlearn` library with these pre-computed parameters.
* **Output:** `hangman_hmm.pkl` - A serialized file containing the HMM model and letter-to-index mappings.

### 2. Cell 2: Q-Learning Agent Training

* **Purpose:** Trains the Q-learning agent using the HMM as an oracle.
* **Input:** `hangman_hmm.pkl` (from Cell 1), `corpus.txt` (to populate the game environment).
* **Process:**
    * Defines the `HangmanEnv` for training.
    * Loads the HMM.
    * Defines the HMM oracle function (`get_hmm_ranked_guesses`) that provides the top-N letter guesses.
    * Runs the Q-learning algorithm for 150,000 episodes, populating a `(7, 7, 5)` Q-table.
    * Plots the agent's win rate over time as a moving average.
* **Output:** `q_table.npy` - The final trained Q-table.

### 3. Cell 3: Evaluation

* **Purpose:** Evaluates the trained agent against the official test set and calculates the final score.
* **Input:**
    * `/kaggle/input/dataset/test.txt` (The evaluation word list)
    * `hangman_hmm.pkl` (from Cell 1)
    * `q_table.npy` (from Cell 2)
* **Process:**
    * Loads the test words, HMM, and Q-table.
    * Initializes the evaluation environment with a fixed seed (`random.seed(42)`) for reproducible results.
    * Runs the agent (in pure-exploitation mode) over all 2,000 test words.
    * Tracks wins, wrong guesses, and repeated guesses.
* **Output:** A printed report of the final hackathon score.

## Final Evaluation Results

The agent's performance was evaluated based on the hackathon's scoring formula:
`Score = (Success_Rate * 2000) - (Total_Wrong_Guesses * 5) - (Total_Repeated_Guesses * 2)`

| Metric | Value |
| :--- | :--- |
| **Final Score** | **-55316** |
| Total Games Played | 2000 |
| Total Wins | 454 (22.70%) |
| Total Wrong Guesses | 11,154 |
| Total Repeated Guesses | 0 |
| Avg. Wrong Guesses | 5.577 |

## Dependencies

* `numpy`
* `joblib`
* `hmmlearn`
* `tqdm`
* `matplotlib`
