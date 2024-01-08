class Experience():
    def __init__(self, orders, customers, feasible_actions, time):
        self.orders = orders
        self.customers = customers
        self.feasible_actions = feasible_actions
        self.time = time
        self.formatting_next = None
        self.formatting_current = None
