from bppy import *
# from util import *



# from eventsUtilities import EventHandler

# event_handler = EventHandler()


class BPwrapper():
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
		self.ess = self.bprog.event_selection_strategy
		self.tickets = self.bprog.tickets
		self.selectable_events = self.ess.selectable_events(self.tickets)
		self.listener = self.bprog.listener
		self.initialized = True


	def update_selectable_events(self):
		self.selectable_events = self.ess.selectable_events(self.tickets)

	def advance_randomly(self) -> BEvent:
		chosen_event = self.ess.select(self.tickets)
		self.choose_event(chosen_event)
		return chosen_event

	def choose_event(self, event: BEvent):
		if event in self.selectable_events:
			print("sorry event is not selectable", event)
			self.bprog.advance_bthreads(self.bprog.tickets, event)
			self.update_selectable_events()


	def listen(self, event: BEvent):
		if self.listener:
			self.listener.event_selected(b_program=self.bprog, event=event)

	def get_selectable_events(self):
		return self.selectable_events
	
	def run(self,):
		self.bprog.run()

	def super_step(self, event: BEvent):
		self.bprog.super_step(event)

	def super_step_internal(self, event: BEvent):
		interrupted = False
		while event is not None and not interrupted:
			if self.bprog.listener:
				interrupted = self.bprog.listener.event_selected(b_program=self, event=event)

			self.choose_event(event)
			event = self.bprog.next_event()

