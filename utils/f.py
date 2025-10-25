# pick_and_place
# touch
# move
# pick

gpt3_context = """
objects = [red block, yellow block, blue block, green bowl]
occluded_rate = [0.9, 0.2, 0.4, 0.6]
# move all the blocks to the top left corner.
robot.pick_and_place(blue block, top left corner) - sub step 1
robot.pick_and_place(red block, top left corner) - sub step 2
robot.pick_and_place(yellow block, top left corner) - sub step 3
done()

objects = [red block, yellow block, blue block, green bowl]
# put the yellow one the green thing.
robot.pick_and_place(yellow block, green bowl)
done()

objects = [yellow block, blue block, red block]
# move the light colored block to the middle.
robot.pick_and_place(yellow block, middle)
done()

objects = [blue block, green bowl, red block, yellow bowl, green block]
# stack the blocks.
robot.pick_and_place(green block, blue block)
robot.pick_and_place(red block, green block)
done()

objects = [red block, blue block, green bowl, blue bowl, yellow block, green block]
# group the blue objects together.
robot.pick_and_place(blue block, blue bowl)
done()

objects = [green bowl, red block, green block, red bowl, yellow bowl, yellow block]
# sort all the blocks into their matching color bowls.
robot.pick_and_place(green block, green bowl)
robot.pick_and_place(red block, red bowl)
robot.pick_and_place(yellow block, yellow bowl)
done()

objects = [red button, yellow block, blue block, green bowl]
occluded_rate = [0.9, 0.2, 0.4, 0.6]
# press the button then putting all blocks into their matching color bowls.
robot.touch(red button) - sub step 1
robot.pick_and_place(blue block, green bowl) - sub step 2
robot.pick_and_place(red block, red bowl) - sub step 3
robot.pick_and_place(yellow block, yellow bowl) - sub step 4
done()
"""

# handle the problem as a hierarchical tasks.

drl_context = """
objects = [red block, yellow block, blue block, green bowl]
occluded_rate = [0.9, 0.2, 0.4, 0.6]
# move all the blocks to the top left corner.
robot.pick_and_place(blue block, top left corner)
success = 0

objects = [red block, yellow block, blue block, green bowl]
occluded_rates = [0.9, 0.2, 0.4, 0.6]
# move all the blocks to the top left corner.
robot.pick_and_place(red block, top left corner)
success = 0

objects = [red block, yellow block, blue block, green bowl]
occluded_rate = [0.9, 0.2, 0.4, 0.6]
# move all the blocks to the top left corner.
robot.pick_and_place(yellow block, top left corner)
success = 0
"""