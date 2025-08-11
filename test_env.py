import numpy as np
from envs.kuhn import KuhnEnv

env = KuhnEnv()
obs, mask = env.reset()
print("--- NEW GAME ---")
print(f"Starting player: {env.to_play}")
print(f"obs: {obs}, mask: {mask}")

done = False
step_num = 0
while not done:
    legal = np.where(mask == 1)[0]
    action = np.random.choice(legal)
    print(
        f"\nStep {step_num} | player {env.to_play} -> action {action} "
        f"({'check/call' if action==0 else 'bet' if action==1 else 'fold'})"
    )

    nxt, reward, done, info = env.step(int(action))
    print(f"reward: {reward}, done: {done}")

    if done or nxt is None:  # terminal: no next obs/mask
        print(
            f"FINAL history: {info['history']}, pot={info['pot']}, "
            f"p1_card={info['p1_card']}, p2_card={info['p2_card']}"
        )
        break
    else:
        obs, mask = nxt

    step_num += 1
