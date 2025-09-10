import numpy as np
from scipy import sparse


class LogisticRegression:
    def __init__(self):
        self.w = None
        self.loss_history = None

    def train(self, x, y, learning_rate=1e-3, reg=1e-5, num_iters=100,
              batch_size=200, verbose=False):
        x = LogisticRegression.append_biases(x)
        num_train, dim = x.shape

        if self.w is None:
            self.w = np.random.randn(dim) * 0.01

        self.loss_history = []

        for it in range(num_iters):
            indices = np.random.choice(num_train, batch_size, replace=True)
            x_batch = x[indices]
            y_batch = y[indices]

            loss, gradW = self.loss(x_batch, y_batch, reg)
            self.loss_history.append(loss)

            self.w -= learning_rate * gradW

            if verbose and it % 100 == 0:
                print(f'iteration {it}/{num_iters}: loss {loss:.6f}')

        return self

    def predict_proba(self, x, append_bias=False):
        if append_bias:
            x = LogisticRegression.append_biases(x)

        z = x.dot(self.w)

        p1 = 1 / (1 + np.exp(-z))
        p0 = 1 - p1

        y_proba = np.vstack([p0, p1]).T
        return y_proba

    def predict(self, x):
        proba = self.predict_proba(x, append_bias=True)
        p1 = proba[:, 1]
        y_pred = (p1 >= 0.5).astype(int)
        return y_pred

    def loss(self, x_batch, y_batch, reg):
        N = x_batch.shape[0]

        z = x_batch.dot(self.w)
        p = 1 / (1 + np.exp(-z))

        eps = 1e-12
        loss_data = - (y_batch * np.log(p + eps) + (1 - y_batch) * np.log(1 - p + eps))
        loss = np.mean(loss_data)

        w_no_bias = self.w.copy()
        w_no_bias[-1] = 0
        loss += 0.5 * reg * np.sum(w_no_bias ** 2)

        dz = (p - y_batch) / N
        grad = x_batch.T.dot(dz)
        grad += reg * w_no_bias

        return loss, grad

    @staticmethod
    def append_biases(x):
        ones = np.ones((x.shape[0], 1))
        return sparse.hstack([x, ones]).tocsr()