import vild
import imageio
import openai
from agent.DQN import DQNAgent
from utils.enable import Arrange
from utils.topo_sort import Topo
from VLMs import caption_image, prompt

gpt_version = "text-davinci-002"
def LM(prompt, max_tokens=128, temperature=0, stop=None):
  response = openai.Completion.create(engine=gpt_version, prompt=prompt, max_tokens=max_tokens, temperature=temperature, stop=stop)
  return response["choices"][0]["text"].strip()

def VLM(img):
  imageio.imwrite('tmp.jpg', img)
  found_objects = vild(image_path, category_name_string, vild_params, plot_on=True)
  return 'objects = [' + ', '.join([f'\"{o}\"' for o in found_objects]) + ']'

user_input = 'sort the blocks in the way you think it best fits'  #@param {type:"string"}

if user_input[-1] != '.':
  user_input += '.'

context += '# ' + user_input + '\n'
response = LM(context, stop=['#', 'objects ='])
context += response + '\n'

step_text = ''
def pick_and_place(obj1, obj2):
  global step_text
  step_text = f'Pick the {obj1} and place it on the {obj2}.'

# Execute commands given by LM.
step_cmds = response.split('\n')
print('LM generated plan:')

def gpt3_call(engine="text-ada-001", prompt="", max_tokens=128, temperature=0,
              logprobs=1, echo=False):
  full_query = ""
  for p in prompt:
    full_query += p
  id = tuple((engine, full_query, max_tokens, temperature, logprobs, echo))
  if id in LLM_CACHE.keys():
    print('cache hit, returning')
    response = LLM_CACHE[id]
  else:
    response = openai.Completion.create(engine=engine,
                                        prompt=prompt,
                                        max_tokens=max_tokens,
                                        temperature=temperature,
                                        logprobs=logprobs,
                                        echo=echo)
    LLM_CACHE[id] = response
  return response


def gpt3_scoring(query, options, engine="text-ada-001", limit_num_options=None, option_start="\n", verbose=False,
                 print_tokens=False):
  if limit_num_options:
    options = options[:limit_num_options]
  verbose and print("Scoring", len(options), "options")
  gpt3_prompt_options = [query + option for option in options]
  response = gpt3_call(
    engine=engine,
    prompt=gpt3_prompt_options,
    max_tokens=0,
    logprobs=1,
    temperature=0,
    echo=True, )

  scores = {}
  for option, choice in zip(options, response["choices"]):
    tokens = choice["logprobs"]["tokens"]
    token_logprobs = choice["logprobs"]["token_logprobs"]

    total_logprob = 0
    for token, token_logprob in zip(reversed(tokens), reversed(token_logprobs)):
      print_tokens and print(token, token_logprob)
      if option_start is None and not token in option:
        break
      if token == option_start:
        break
      total_logprob += token_logprob
    scores[option] = total_logprob

  for i, option in enumerate(sorted(scores.items(), key=lambda x: -x[1])):
    verbose and print(option[1], "\t", option[0])
    if i >= 10:
      break

  return scores, response


def task_arrangement():
  affordance_scores = []
  LLMs_scores, responses = gpt3_scoring()
  LLMs_scores = {response: LLMs_score for response, LLMs_score in zip(responses, LLMs_scores)}

  for task in responses:
    affordance_scores[task].append(DQNAgent(task))
  task_scores = sorted(LLMs_scores*affordance_scores, key=lambda x: x.values(), reverse=False)

  return task_scores.keys()

def step_to_nlp(step):
  #  adding more action
  step = step.replace("robot.pick_and_place(", "")
  step = step.replace(")", "")
  pick, place = step.split(", ")
  return "Pick the " + pick + " and place it on the " + place + "."


if __name__ == "__main__":
  image = None
  query = "sort the blocks in the way you think it best fits"

  arrangement = Arrange()
  sorting = Topo()

  termination_string = "done()"

  # options = make_options(PICK_TARGETS, PLACE_TARGETS, termination_string=termination_string)
  options, _ = caption_image(image, prompt.replace(query))

  arrangement.task_quality(options)

  task = sorting.sort(arrangement.Q0,
                      arrangement.edges,
                      arrangement.conflicted_removed,
                      options
                      )

  # affordance_scores = affordance_scoring(options, found_objects, block_name="box", bowl_name="circle", verbose=False, termination_string=termination_string)
  #
  # combined_scores = {option: np.exp(llm_scores[option]) * affordance_scores[option] for option in options}
  # combined_scores = normalize_scores(combined_scores)
  # selected_task = max(combined_scores, key=combined_scores.get)
  # print("Selecting: ", selected_task)

