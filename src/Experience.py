class Experience():
    def __init__(self, orders, customers, order_feasible_actions, customer_feasible_actions, decision_epoch):
        self.orders = orders
        self.customers = customers
        self.order_feasible_actions = order_feasible_actions
        self.customer_feasible_actions = customer_feasible_actions
        self.decision_epoch = decision_epoch
        self.formatting = None
