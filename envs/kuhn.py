# envs/kuhn.py
# Minimal Kuhn Poker environment (2 players).
# Actions: 0=CHECK/CALL, 1=BET, 2=FOLD
# Observation: [3 one-hot private card] + [4 one-hot history bucket ("", "c", "b", "cb")] + [1 player-flag]
# Reward: scalar from P1's perspective only; terminal-only payouts {±2, ±3, ±4}

from __future__ import annotations
from typing import Optional, Tuple, Dict
import numpy as np

CHECK_CALL = 0
BET = 1
FOLD = 2
_TERMINALS = {"cc", "bc", "cbc", "bf", "cbf"}


class KuhnEnv:
    """
    Tiny two-player Kuhn Poker.

    Public API:
      - reset() -> (obs, mask)
      - step(action) -> ((obs, mask) | None, reward_from_p1_perspective, done, info)
      - obs() -> (obs, mask) for current player-to-act
      - valid_action_mask() -> mask over [CHECK/CALL, BET, FOLD]

    Notes:
      * Rewards are from P1's perspective only.
      * Only terminal steps return a nonzero reward.
      * Alternates the starting player each hand to avoid position bias.
    """

    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.RandomState(seed)
        self.ante = 1

        # Game state
        self.p1_card: int = -1
        self.p2_card: int = -1
        self.history: str = ""
        self.to_play: int = 0
        self.terminal: bool = False
        self.last_bettor: Optional[int] = None
        self.p1_reward: float = 0.0
        self.pot_at_terminal: int = 0

        # Button alternation (who acts first at start of hand)
        self._button: int = 0  # 0=P1 starts first hand; then alternates

        self.reset()

    # ---------------- Core API ----------------

    def seed(self, seed: Optional[int]) -> None:
        """Set RNG seed for deterministic deals (NumPy)."""
        self.rng = np.random.RandomState(seed)

    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Deal cards, clear history, alternate starting player, and return (obs, mask).
        Alternating start removes first-player EV bias in random play/self-play.
        """
        deck = np.array([0, 1, 2], dtype=np.int32)
        self.rng.shuffle(deck)
        self.p1_card, self.p2_card = int(deck[0]), int(deck[1])

        self.history = ""
        self.to_play = self._button  # start with current button
        self._button ^= 1  # flip for next hand

        self.terminal = False
        self.last_bettor = None
        self.p1_reward = 0.0
        self.pot_at_terminal = 0

        return self.obs()

    def obs(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (observation, action_mask) for current player-to-act."""
        assert not self.terminal, "obs() called in terminal state"
        # Private card one-hot (3)
        my_card = self.p1_card if self.to_play == 0 else self.p2_card
        card_one = np.zeros(3, dtype=np.float32)
        card_one[my_card] = 1.0

        # History bucket one-hot (4) over {"", "c", "b", "cb"}
        h_bucket = self._history_bucket(self.history)
        hist_one = np.zeros(4, dtype=np.float32)
        hist_one[h_bucket] = 1.0

        # Player flag (1): 1.0 if P1 to act else 0.0
        player_flag = np.array([1.0 if self.to_play == 0 else 0.0], dtype=np.float32)

        obs = np.concatenate([card_one, hist_one, player_flag], axis=0)
        mask = self.valid_action_mask()
        return obs, mask

    def valid_action_mask(self) -> np.ndarray:
        """Binary mask over [CHECK/CALL, BET, FOLD] given current history."""
        if self.terminal:
            return np.zeros(3, dtype=np.float32)
        h = self.history
        if h == "":
            return np.array([1, 1, 0], dtype=np.float32)  # c or b
        if h == "c":
            return np.array([1, 1, 0], dtype=np.float32)  # c or b
        if h == "b":
            return np.array([1, 0, 1], dtype=np.float32)  # call or fold
        if h == "cb":
            return np.array([1, 0, 1], dtype=np.float32)  # call or fold
        return np.zeros(3, dtype=np.float32)

    def step(
        self, action: int
    ) -> Tuple[Optional[Tuple[np.ndarray, np.ndarray]], float, bool, Dict]:
        """
        Apply action for current player; return:
          ((next_obs, next_mask) or None if terminal, p1_reward, done, info)
        Rewards are from P1's perspective. Non-terminal steps return reward=0.0.
        """
        assert not self.terminal, "step() called after terminal"
        mask = self.valid_action_mask()
        assert 0 <= action <= 2, f"Invalid action id {action}"
        assert (
            mask[action] > 0.5
        ), f"Illegal action {action} in history '{self.history}'"

        if self.history == "":
            if action == CHECK_CALL:
                self.history = "c"
                self._swap_player()
            elif action == BET:
                self.history = "b"
                self.last_bettor = self.to_play
                self._swap_player()
            else:
                raise ValueError("FOLD invalid at start state")

        elif self.history == "c":
            if action == CHECK_CALL:
                self.history = "cc"
                self._resolve(showdown=True, bet_called=False)
            elif action == BET:
                self.history = "cb"
                self.last_bettor = self.to_play
                self._swap_player()
            else:
                raise ValueError("FOLD invalid after 'c' (no bet yet)")

        elif self.history == "b":
            if action == CHECK_CALL:
                self.history = "bc"
                self._resolve(showdown=True, bet_called=True)
            elif action == FOLD:
                self.history = "bf"
                self._resolve(showdown=False, bet_called=False)
            else:
                raise ValueError("BET invalid facing a bet (use call or fold)")

        elif self.history == "cb":
            if action == CHECK_CALL:
                self.history = "cbc"
                self._resolve(showdown=True, bet_called=True)
            elif action == FOLD:
                self.history = "cbf"
                self._resolve(showdown=False, bet_called=False)
            else:
                raise ValueError("BET invalid after 'cb' (facing a bet)")

        # Output
        if self.terminal:
            info = {
                "p1_card": int(self.p1_card),
                "p2_card": int(self.p2_card),
                "history": self.history,
                "last_bettor": self.last_bettor,
                "pot": int(self.pot_at_terminal),
            }
            return None, float(self.p1_reward), True, info
        else:
            next_obs, next_mask = self.obs()
            return (next_obs, next_mask), 0.0, False, {"history": self.history}

    # ---------------- Internal helpers ----------------

    @staticmethod
    def _history_bucket(h: str) -> int:
        """Map full history to one of 4 observation buckets: '', 'c', 'b', 'cb'."""
        if h in ("", "c", "b", "cb"):
            return {"": 0, "c": 1, "b": 2, "cb": 3}[h]
        if h.startswith("cb"):
            return 3
        if h.startswith("b"):
            return 2
        if h.startswith("c"):
            return 1
        return 0

    def _swap_player(self) -> None:
        self.to_play ^= 1

    def _resolve(self, showdown: bool, bet_called: bool) -> None:
        """Set terminal flag and compute p1_reward/pot based on current state."""
        assert (
            self.history in _TERMINALS
        ), f"Resolve called with non-terminal history '{self.history}'"
        self.terminal = True

        if showdown:
            p1, p2 = self.p1_card, self.p2_card
            p1_wins = p1 > p2
            pot = 4 if bet_called else 2
            self.pot_at_terminal = pot
            self.p1_reward = float(+pot if p1_wins else -pot)
        else:
            # Fold after a bet: bettor wins antes + their bet = 3
            assert self.last_bettor in (
                0,
                1,
            ), "last_bettor not set before fold resolution"
            self.pot_at_terminal = 3
            self.p1_reward = float(+3 if self.last_bettor == 0 else -3)

        assert self.p1_reward in (
            -4.0,
            -3.0,
            -2.0,
            2.0,
            3.0,
            4.0,
        ), f"Unexpected payoff {self.p1_reward}"


# --------------- Optional: quick manual check ---------------
if __name__ == "__main__":
    env = KuhnEnv(seed=42)
    total = 0.0
    for _ in range(10):
        obs, mask = env.reset()
        done = False
        while not done:
            a = np.random.choice([0, 1, 2], p=(mask / mask.sum()))
            nxt, r, done, info = env.step(int(a))
            if done:
                total += r
                print(f"Terminal {env.history}, reward(P1)={r}, info={info}")
            else:
                obs, mask = nxt
    print("Total over 10 hands (P1 perspective):", total)
