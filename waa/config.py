"""Global constants shared by every module (reward magnitudes, grid size, thresholds)."""

GRID = 15                 # 15 x 15 grid
N_OBJECTS = 10
TYPES = ("cup", "bowl", "bottle")
COLORS = ("red", "blue", "green")
SIDES = ("left", "right")

# Reward magnitudes (chosen on a small development run, then held fixed)
R_CORRECT = 10.0          # +R for fetching the correct object
P_WRONG = 10.0            # -P for fetching a wrong object
W_STEP = 0.2              # -w per time step (decision steps and robot travel steps)
L_LATE = -4.0             # person reached the goal before the robot helped (help too late)
ASK_WHICH_MULT = 3.0      # open-ended "Which one?" costs 3c
MAX_QUESTIONS = 3         # at most 3 yes/no questions per episode
T_MAX = 80                # hard episode cap (counts as "late")
GAMMA = 0.95

# Belief-summary thresholds
CONF_LOW, CONF_HIGH = 0.50, 0.85
PLAUSIBLE = 0.05          # an object is "plausible" if b(g) >= 0.05 (uniform start = 0.10)
EPS_FLOOR = 0.01          # answer-model floor so one wrong answer never zeroes the true goal

ACTIONS = ("watch", "ask", "act")
