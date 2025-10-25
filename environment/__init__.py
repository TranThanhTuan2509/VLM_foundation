from gym.envs.registration import register

register(
    id='LanguageLearning-v1',
    entry_point='environment.languagelearning:LanguageLearning',
    max_episode_steps=40,
)