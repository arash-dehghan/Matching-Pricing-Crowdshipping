class MatchingNeurADP():
	def __init__(self, envt, load_model_loc=''):
		self.envt = envt

	def get_value(self, experience):
		formatted_experience = self._format_experience(experience)
		
	def _format_experience(self, experience):
	    action_inputs_all_agents = None

	    if experience.formatting is None:
	    	experience.formatting = self._get_next_state_input(experience)

        # # Check if the experience has already been formatted and stored
        # if not (self.__class__.__name__ in experience.representation):
        #     # Format and store the post-decision state data for the experience
        #     experience.representation[self.__class__.__name__] = self._get_input_batch_next_state(experience)

        # # Determine which batch input to use based on whether current or next state is needed
        # if is_current:
        #     # Format the current state of each agent in the experience
        #     batch_input = self._format_input_batch([[agent] for agent in experience.agents], 
        #                                            experience.time, experience.num_past_requests, 
        #                                            experience.num_past_on_break, experience.num_past_at_warehouse, 
        #                                            experience.num_past_cap)
        # else:
        #     # Use the stored formatted post-decision state data
        #     batch_input = deepcopy(experience.representation[self.__class__.__name__])

        # # Combine the batch inputs from all experiences
        # if action_inputs_all_agents is None:
        #     action_inputs_all_agents = batch_input

	    # assert action_inputs_all_agents is not None

	def _get_next_state_input(self, experience):
		orders_actions = []

		for order, actions in experience.order_feasible_actions.items():
			print(order)
			print(actions)
			exit()

		# for order, order_feasible_actions in zip(experience.orders, experience.feasible_actions):
			# print(order)
			# print(order_feasible_actions)
			# exit()

	    # # List to store post-action states for all agents
	    # all_agents_post_actions = []

	    # # Iterate over each agent and their feasible actions
	    # for agent, feasible_actions in zip(experience.agents, experience.feasible_actions_all_agents):
	    #     agents_post_actions = []

	    #     # Iterate over feasible actions for the current agent
	    #     for action in feasible_actions:
	    #         # Create a new agent instance for each action to simulate its outcome
	    #         agent_next_time = deepcopy(agent)

	    #         # If the action involves picking up orders, update the agent's state accordingly
	    #         if len(action[0]) != 0:
	    #             agent_next_time.orders_to_pickup = deepcopy(action[0])

	    #         # Simulate the agent's motion to get the next state after taking the action
	    #         self.envt.simulate_vehicle_motion(agent_next_time)

	    #         # Add the post-action state of the agent to the list
	    #         agents_post_actions.append(agent_next_time)

	    #     # Ensure the number of post-action states matches the number of feasible actions
	    #     assert len(feasible_actions) == len(agents_post_actions)

	    #     # Append the list of post-action states for the current agent to the overall list
	    #     all_agents_post_actions.append(agents_post_actions)

	    # # Calculate the time for the next state
	    # next_time = experience.time + self.envt.epoch_length

	    # # Format the batch of next-state inputs for all agents
	    # return self._format_input_batch(all_agents_post_actions, next_time, experience.num_requests, 
	    #                                 experience.num_agents_on_break, experience.num_agents_at_warehouse, 
	    #                                 experience.avg_capacity_vehicles)