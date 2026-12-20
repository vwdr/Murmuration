"""Recover station phases from complex pair measurements of a point reference."""
import numpy as np
import dynamics as D


def synchronize(reference):
    """Equal weights, complete graph. Solve the spectral phase relaxation.

    For a point reference with gains g, V_ij / flux = g_i conj(g_j).
    The unknown common phase cancels in the estimated pair products.
    """
    a = np.asarray(reference,dtype=complex)
    if a.shape[-1]!=len(D.I) or not np.all(np.isfinite(a)):
        raise ValueError('Expected a finite reference for each pair')
    if np.any(np.max(abs(a),axis=-1)==0):
        raise ValueError('No reference signal')
    gram = np.zeros(a.shape[:-1]+(D.N,D.N),dtype=complex)
    gram[...,D.I,D.J] = a
    gram[...,D.J,D.I] = a.conj()
    vec = np.linalg.eigh(gram)[1][...,-1]
    g = vec/np.maximum(abs(vec),1e-15)
    return g[...,D.I]*g[...,D.J].conj()


def reference_data(phase,seed,sigma,flux=.20):
    noise = np.random.default_rng([seed,9001]).normal(size=(2,)+phase.shape)
    return flux*phase+sigma*(noise[0]+1j*noise[1])
