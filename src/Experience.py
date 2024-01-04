class Experience():
    def __init__(self, orders, customers, order_feasible_actions, customer_feasible_actions, feasible_actions, time):
        self.orders = orders
        self.customers = customers
        self.order_feasible_actions = order_feasible_actions
        self.customer_feasible_actions = customer_feasible_actions
        self.feasible_actions = feasible_actions
        self.time = time
        self.formatting_next = None
        self.formatting_current = None
