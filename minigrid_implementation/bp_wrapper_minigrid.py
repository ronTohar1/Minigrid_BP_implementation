from time import time
from typing import List
from bppy import *

from minigrid_implementation.custome_ess import MinigridCustomeESS
from minigrid_implementation.utilities import *
# from util import *
import torch
import torch.nn.functional as F



# from eventsUtilities import EventHandler

# event_handler = EventHandler()


class BPwrapperMinigrid():
	def __init__(self):
		self.ess: EventSelectionStrategy = None
		self.bprog: BProgram = None
		self.selectable_events = None
		self.tickets = None
		self.listener = None
		self.initialized = False

	def reset(self, bprogram: BProgram):
		self.bprog = bprogram
		self.bprog.setup()
		self.ess: MinigridCustomeESS = self.bprog.event_selection_strategy
		# if not type(self.ess) == MinigridCustomeESS:
			# raise TypeError(f"Event selection strategy should be of type MinigridCustomeESS and is {type(self.ess)}")
		self.tickets = self.bprog.tickets
		# self.selectable_events = self.ess.selectable_events(self.tickets)
		self.listener = self.bprog.listener
		self.initialized = True


	# def update_selectable_events(self):
	# 	self.selectable_events = self.ess.selectable_events(self.tickets)
	
	def is_selectable(self, event: BEvent) -> bool:
		return self.ess.is_selectable_event(event, self.tickets)

	def advance_randomly(self) -> BEvent:
		chosen_event = self.ess.select(self.tickets)
		self.choose_event(chosen_event)
		return chosen_event
	
	def choose_event(self, event: BEvent):
		if self.is_selectable(event):
			self.bprog.advance_bthreads(self.bprog.tickets, event)
			return True
		else:
			return False
		
	def choose_valid_event_from_list(self, events: List[BEvent]):
		for event in events:
			if self.choose_event(event):
				return True
		return False

	def listen(self, event: BEvent):
		if self.listener:
			self.listener.event_selected(b_program=self.bprog, event=event)

	def get_selectable_events(self):
		return self.selectable_events
	
	def run(self,):
		self.bprog.run()

	def super_step(self, event: BEvent):
		self.bprog.super_step(event)

	# Super step with internal action. This means it could be blocked so we need to check it.
	def super_step_internal(self, event: BEvent):
		interrupted = False
		while event is not None and not interrupted:
			
			# The only time this could be false is if the first event is not selectable (otherwise the rest are internal events that are selected by the ess so they are always selectable)
			event_chosen = self.choose_event(event)
			if self.bprog.listener and event_chosen:
				interrupted = self.bprog.listener.event_selected(b_program=self.bprog, event=event)
			event = self.bprog.next_event()

	def advance_randomly_until_done(self):
		interrupted = False
		event = self.bprog.next_event()
		while event is not None and not interrupted:
			print("choosing event", event)
			# The only time this could be false is if the first event is not selectable (otherwise the rest are internal events that are selected by the ess so they are always selectable)
			event_chosen = self.choose_event(event)
			if self.bprog.listener and event_chosen:
				interrupted = self.bprog.listener.event_selected(b_program=self.bprog, event=event)
			event = self.bprog.next_event()

	def get_bthreads_rewards(self):
		return [x.get("localReward", 0) for x in self.bprog.tickets]
	
	def is_terminated(self):
		return any([x.get("terminated", False) for x in self.bprog.tickets])
	
	def get_current_states(self) -> torch.Tensor:
		states = [x.get("state", BTHREAD_FINISHED_STATE) for x in self.bprog.tickets]
		states = [s for s in states if s != BTHREAD_IGNORE_STATE]
		if any([ s < MIN_BTHREAD_VALUE or s > MAX_BTHREAD_VALUE for s in states]):
			raise ValueError(f"A BThread state is out of bounds")
		# states = self._normalize_states(states)
		states = self.to_one_hot_torch(torch.tensor(states), min_val=MIN_BTHREAD_VALUE, max_val=MAX_BTHREAD_VALUE)
		return states
	
	def to_one_hot_torch(self, tensor, min_val, max_val):
		num_classes = max_val - min_val + 1
		
		shifted = tensor - min_val
		return F.one_hot(shifted, num_classes=num_classes).float()
	
	def _normalize_states(self, states):
		if len(states) == 0:
			return states
		min_state = MAX_BTHREAD_VALUE
		max_state = MIN_BTHREAD_VALUE
		normalize = lambda x: (x - min_state) / (max_state - min_state)
		return [normalize(s) for s in states]	
	
	def is_truncated(self):
		return any([x.get("truncated", False) for x in self.bprog.tickets])


