class Experience():
    def __init__(self, previous_orders, orders, customers, feasible_actions, auxiliary, previous_auxiliary, time):
        self.previous_orders = previous_orders
        self.orders = orders
        self.customers = customers
        self.feasible_actions = feasible_actions
        self.auxiliary = auxiliary
        self.previous_auxiliary = previous_auxiliary
        self.time = time
        self.formatting_next = None
        self.formatting_current = None
