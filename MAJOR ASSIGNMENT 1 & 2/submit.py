import numpy as np
import sklearn
from sklearn.metrics.pairwise import polynomial_kernel

# You are allowed to import any submodules of sklearn e.g. metrics.pairwise to construct kernel Gram matrices
# You are not allowed to use other libraries such as scipy, keras, tensorflow etc

# SUBMIT YOUR CODE AS A SINGLE PYTHON (.PY) FILE INSIDE A ZIP ARCHIVE
# THE NAME OF THE PYTHON FILE MUST BE submit.py

# DO NOT CHANGE THE NAME OF THE METHODS my_kernel, my_decode etc BELOW
# THESE WILL BE INVOKED BY THE EVALUATION SCRIPT. CHANGING THESE NAMES WILL CAUSE EVALUATION FAILURE

# You may define any new functions, variables, classes here

################################
# Non Editable Region Starting #
################################
def my_kernel( X1, Z1, X2, Z2 ):
################################
#  Non Editable Region Ending  #
################################

	# Use this method to compute Gram matrices for your proposed kernel
	# Your kernel matrix will be used to train a kernel ridge regressor
	    # The following will ensure X1 and X2 are 1D arrays
		X1 = np.asarray(X1).reshape(-1)
		X2 = np.asarray(X2).reshape(-1)

		# this ensures Z1 and Z2 are proper NumPy arrays
		Z1 = np.asarray(Z1)
		Z2 = np.asarray(Z2)

		# Polynomial kernel hyperparameters
		bias_const = 1.0   # constant term added in the final kernel
		degree = 3         # degree of the polynomial kernel
		coeff = 10         # polynomial kernel coefficient

		# Compute polynomial kernel K_z(z, z')
		# This returns a matrix where Kz[i, j] = (z1[i] · z2[j] + coeff)^degree
		Kz = polynomial_kernel(Z1, Z2, degree, coeff)

		# Semi-parametric kernel:
		#   G(x, z ; x', z') = (x * x') * K_z(z, z') + 1
		# The outer product X1 * X2 forms the multiplicative term
		G = (X1[:, None] * X2[None, :]) * Kz + 1.0

		# Return the final kernel matrix
		return G

	


# Helper: invert a single 33-dim model to 4 non-negative delay vectors
def invert_model_to_delays(model):
    N = 32
    alpha = np.copy(model[:N])
    beta = np.zeros(N)
    beta[N-1] = model[N]

    diff1 = alpha + beta
    diff2 = alpha - beta

    a_delays = np.maximum(0, diff1)
    b_delays = np.maximum(0, -diff1)
    c_delays = np.maximum(0, diff2)
    d_delays = np.maximum(0, -diff2)

    return a_delays, b_delays, c_delays, d_delays

################################
# Non Editable Region Starting #
################################
def my_decode( w ):
################################
#  Non Editable Region Ending  #
################################

	# Use this method to invert a PUF linear model to get back delays
	# w is a single 1089-dim vector (last dimension being the bias term)
	# The output should be eight 32-dimensional vectors
	w = np.asarray(w, dtype=float).flatten()
	N = 33
	k = 32

	# Handle near-zero input
	if np.linalg.norm(w) < 1e-12:
		z = np.zeros(k)
		return z, z, z, z, z, z, z, z

	# Reshape to 33x33 matrix
	W = w.reshape(N, N)

	# --- Anchor method ---
	# We identify the dominant entry in the 33×33 model matrix as an "anchor",
	# treating its row and column as representative pure components. By normalizing
	# these anchor-aligned vectors, we extract two basis vectors (u_final, v_final)
	# that serve as non-negative delay components for reconstructing the PUF model.
	idx_max = np.argmax(np.abs(W))
	row_max = idx_max // N
	col_max = idx_max % N
	anchor_val = W[row_max, col_max]

	# handling near zero again
	if np.abs(anchor_val) < 1e-12:
		z = np.zeros(k)
		return z, z, z, z, z, z, z, z

	# u_final[row_max] = 1, v_final[col_max] = W[row_max, col_max]
	u_final = W[:, col_max] / W[row_max, col_max]
	v_final = W[row_max, :]

	# Convert u, v to non-negative delays
	a, b, c, d = invert_model_to_delays(u_final)
	p, q, r, s = invert_model_to_delays(v_final)

	return a, b, c, d, p, q, r, s

