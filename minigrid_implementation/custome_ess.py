from bppy.model.event_selection.event_selection_strategy import EventSelectionStrategy
from bppy.model.b_event import BEvent
from bppy.model.event_set import EmptyEventSet, EventSet, EventSetList
import random
from collections.abc import Iterable
import numpy as np


class MinigridCustomeESS(EventSelectionStrategy):
    """
    A simple :class:`EventSelectionStrategy
    <bppy.model.event_selection.event_selection_strategy.EventSelectionStrategy>`, which uniformly selects an event
    that is requested and not blocked. It advances all bthreads that requested or waited for the selected event.
    """
    def is_satisfied(self, event, statement):
        """
        Checks whether a bthread should advance based on the selected event and its current sync statement.
        Specifically, It checks whether the statement requests or waits for the selected event.

        Parameters
        ----------
        event : :class:`BEvent <bppy.model.b_event.BEvent>`
            The selected event to be checked against the statement.
        statement : dict
            The bthread's sync statement to check the selected event against.

        Returns
        -------
        bool
            True if the statement requests or waits for the selected event while not blocking it, False otherwise.
        """
        if isinstance(statement.get('block'), BEvent):
            if statement.get('block') == event:
                return False
        else:
            if statement.get('block', EmptyEventSet()).__contains__(event):
                return False
        if isinstance(statement.get('request'), BEvent):
            if isinstance(statement.get('waitFor'), BEvent):
                return statement.get('request') == event or statement.get('waitFor') == event
            else:
                return statement.get('request') == event or statement.get('waitFor', EmptyEventSet()).__contains__(event)
        else:
            if isinstance(statement.get('waitFor'), BEvent):
                return statement.get('request', EmptyEventSet()).__contains__(event) or statement.get('waitFor') == event
            else:
                return statement.get('request', EmptyEventSet()).__contains__(event) or statement.get('waitFor', EmptyEventSet()).__contains__(event)

    def selectable_events(self, statements):
        """
        Returns a set of possible events that can be selected from a list of bthread statements. Specifically,
        the method extracts requested non-blocked events from the provided bthreads statements.

        Parameters
        ----------
        statements : list
            A list of bthreads sync statements from which to extract selectable events.

        Returns
        -------
        set
            A set of events that can be selected.
        """
        possible_events = set()
        blocked_events = set()
        blocking_event_set = EmptyEventSet()

        for statement in statements:
            request = statement.get('request')
            if isinstance(request, Iterable) and not isinstance(request, (str, BEvent)):
                possible_events.update(request)
            elif isinstance(request, BEvent):
                possible_events.add(request)
            elif request is not None:
                raise TypeError("request parameter should be BEvent or iterable")
            if 'block' in statement:
                block = statement.get('block')
                if isinstance(block, BEvent):
                    blocked_events.add(block)
                elif isinstance(block, EventSet):
                    blocking_event_set = EventSetList([blocking_event_set, block])
                else:
                    raise TypeError(f"block parameter should be BEvent or EventSet and is {type(block)}")

        # Convert possible_events to a numpy array for faster filtering
        possible_events = np.array(list(possible_events))
        blocked_events = np.array(list(blocked_events))

        # Define a vectorized function to check if an event is blocked
        def is_blocked(event):
            return blocking_event_set.__contains__(event) or event in blocked_events

        vectorized_is_blocked = np.vectorize(is_blocked)
        possible_events = possible_events[~vectorized_is_blocked(possible_events)]

        # Convert back to a set for consistency with the return type
        possible_events = set(possible_events)
                    

        return possible_events

    def select(self, statements, external_events_queue=[]):
        """
        Selects the next event from the given statements and external events queue.

        This method selects the next event uniformly at random from the set of selectable events If no events can be
        selected from the statements, an event from the external events queue will be selected (or `None` is returned
        if the queue is empty).

        Parameters
        ----------
        statements : list
            A list of bthreads sync statements from which an event will be selected.
        external_events_queue : list, optional
            A list of external events that may be selected.

        Returns
        -------
        :class:`BEvent <bppy.model.b_event.BEvent>` or `None`
            The selected event, or `None` if no event can be selected.
        """
        selectable_events = self.selectable_events(statements)
        if selectable_events:
            return random.choice(tuple(selectable_events))
        else:
            if len(external_events_queue) > 0:
                return external_events_queue.pop(0)
            else:
                return None

