"""Проверки математики и границ документов: python -m unittest discover -s lab1."""

import unittest

import numpy as np
import torch

from experiment import (
    CBOW, DenseNetwork, SkipGram, document_vectors, make_examples,
    make_vocabulary, probability_nll, tokenize,
)


class ExperimentTests(unittest.TestCase):
    def test_softmax_nll_matches_cross_entropy_and_has_gradients(self):
        logits = torch.tensor([[1.2, -0.5, 0.2], [-1.0, 0.5, 2.0]], requires_grad=True)
        labels = torch.tensor([0, 2])
        loss = probability_nll(torch.softmax(logits, dim=1), labels)
        torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(logits, labels))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0)

    def test_classifier_returns_normalized_probabilities(self):
        model = DenseNetwork(4, 3, classification=True).eval()
        probabilities = model(torch.zeros(5, 4))
        torch.testing.assert_close(probabilities.sum(1), torch.ones(5))

    def test_pairs_never_cross_document_boundaries(self):
        docs = [["one", "two"], ["three", "four"]]
        vocab = make_vocabulary(docs, min_count=1)
        examples = make_examples(docs, vocab)["skipgram"]
        pairs = set(zip(*[t.tolist() for t in examples.tensors]))
        self.assertEqual(pairs, {(vocab[a], vocab[b]) for a, b in
                               [("one", "two"), ("two", "one"),
                                ("three", "four"), ("four", "three")]})

    def test_cbow_padding_does_not_change_mean(self):
        model = CBOW(6, 4)
        a = model(torch.tensor([[2, 3]]))
        b = model(torch.tensor([[2, 3, 0, 0]]))
        torch.testing.assert_close(a, b)

    def test_both_word2vec_models_learn(self):
        for model, x in [(CBOW(7, 4), torch.tensor([[2, 3, 0, 0]])),
                         (SkipGram(7, 4), torch.tensor([2]))]:
            before = model.embedding.weight.detach().clone()
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            loss = torch.nn.functional.cross_entropy(model(x), torch.tensor([4]))
            loss.backward()
            optimizer.step()
            self.assertFalse(torch.equal(before, model.embedding.weight))
            torch.testing.assert_close(model.embedding.weight[0], torch.zeros(4))

    def test_empty_document_and_unknown_words_are_safe(self):
        matrix = np.array([[0., 0.], [0., 0.], [2., 4.]])
        vectors = document_vectors([[], ["unknown"], ["known"]], {"known": 2}, matrix)
        np.testing.assert_equal(vectors, [[0, 0], [0, 0], [2, 4]])
        self.assertEqual(tokenize("<b>NEWS</b> https://example.org 123"), ["news"])


if __name__ == "__main__":
    unittest.main()
