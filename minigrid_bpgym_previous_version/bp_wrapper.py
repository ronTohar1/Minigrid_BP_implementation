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

		# self.update_internal_state()

	# def update_internal_state(self):
	# 	while any([e.name == UPDATE_STATE for e in self.selectable_events]):
	# 		# choose the update state event
	# 		update_state_event = [e for e in self.selectable_events if e.name == UPDATE_STATE][0]
	# 		self.choose_event(update_state_event)
	# 		self.update_selectable_events()

	def update_selectable_events(self):
		self.selectable_events = self.ess.selectable_events(self.tickets)

	def advance_randomly(self) -> BEvent:
		chosen_event = self.ess.select(self.tickets)
		self.choose_event(chosen_event)
		return chosen_event

	def choose_event(self, event: BEvent):
		# if event not in self.selectable_events:
			# raise Exception("Tried to choose blocked event!")
		self.listen(event)
		self.bprog.advance_bthreads(self.bprog.tickets, event)
		# self.update_internal_state()
		self.update_selectable_events()

	# Just an idea for now, not sure if it's needed or possible.
	def choose_external_event(self, event: BEvent):
		pass

	def listen(self, event: BEvent):
		if self.listener:
			self.listener.event_selected(b_program=self.bprog, event=event)

	def get_selectable_events(self):
		return self.selectable_events
	
	def run(self,):
		self.bprog.run()

	# This is different from in the server (bgu slurm server) because I don't want to change this file. 
	# no real reason I just want to save it as it was but it might be really better to just change it there 
	# too instaed of adding the super step function in the venv file of bppy....
	def super_step(self, event: BEvent):
		# self.bprog.super_step(event)
		self.bprog.enqueue_external_event(event)
		event = self.bprog.next_event()
		interrupted = False
		while event is not None and not interrupted:
			# if self.bprog.listener:
				# interrupted = self.bprog.listener.event_selected(b_program=self.bprog, event=event)

			self.bprog.advance_bthreads(self.bprog.tickets,event)
			event = self.bprog.next_event()


	# def super_step(self, external_event):
    #     """
    #     Performs a super step in the BProgram.

    #     A super step is a single step in the BProgram that includes an external event.
    #     The method enqueues the external event, selects the next event, and advances the bthreads.

    #     Parameters
    #     ----------
    #     external_event : :class:`BEvent <bppy.model.b_event.BEvent>`
    #         The external event to be enqueued.
    #     """
    #     self.enqueue_external_event(external_event)
    #     event = self.next_event()
    #     interrupted = False
    #     while event is not None and not interrupted:
    #         if self.listener:
    #             interrupted = self.listener.event_selected(b_program=self, event=event)

    #         self.advance_bthreads(self.tickets,event)
    #         event = self.next_event()

    #     # self.run()