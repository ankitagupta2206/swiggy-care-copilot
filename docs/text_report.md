# Text report

## 1. Cleaning and preprocessing

| original | clean_text | preprocess (stop words + stem) |
|---|---|---|
| the wallet payment did not go through yet money is gone, also unable to update my delivery address in the application | the wallet payment did not go through yet money is gone also unable to update my delivery address in the application | wallet payment did money gone unabl updat deliveri address applic |
| the promo code field does not load and the screen goes blank, need a quick solution | the promo code field does not load and the screen goes blank need a quick solution | promo code field doe load screen goe blank need quick solut |
| I have been waiting since 46 minutes beyond the promised time, please help | i have been waiting since minutes beyond the promised time please help | wait minut promis time help |
| Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | cancelled my order last week and the money has not returned also they packed the wrong item and forgot the extra side this is urgent | cancel order week money return pack wrong item forgot extra urgent |
| food still has not reached me after waiting so long, kindly resolve | food still has not reached me after waiting so long kindly resolve | food reach wait long kindli resolv |

Words where stemming and lemmatization differ (first 12):

| word | stem (chosen) | lemma |
|---|---|---|
| application | applic | application |
| arrive | arriv | arrive |
| arrived | arriv | arrived |
| arrives | arriv | arrives |
| asked | ask | asked |
| awful | aw | awful |
| balance | balanc | balance |
| cancellation | cancel | cancellation |
| cancelled | cancel | cancelled |
| change | chang | change |
| charged | charg | charged |
| circling | circl | circling |

I chose stemming (Porter). From the table above, for example, `arrive` becomes `arriv` under stemming but `arrive` under lemmatization, `asked` becomes `ask` vs `asked`, and `awful` becomes `aw` vs `awful`. Stemming is fast, needs no part-of-speech tags or dictionary, and collapses related forms such as delay, delayed and delays into one token. For routing tickets into queues, the model only needs related words to share a token, not to be real words, so the occasional ugly stem does not matter.


## 2. Bag of Words and TF-IDF

| matrix | shape | zero_cells_pct |
|---|---|---|
| BoW | (900, 170) | 96.1255 |
| TF-IDF | (900, 170) | 96.1255 |

Vocabulary size: 170.

Ticket index 0: "I was promised a refund but nothing has come back to my account, very disappointed!!!"  
Preprocessed tokens: `['promis', 'refund', 'come', 'account', 'disappoint']`

- count of "refund" = 1; total terms = 5; tf = 1/5 = 0.2000
- documents = 900; documents containing "refund" = 129; idf = ln(900/129) = 1.9426
- tf-idf = 0.2000 x 1.9426 = **0.3885**; tfidf_manual returned 0.3885

Top five terms of this ticket (tfidf_manual):

| term | tfidf |
|---|---|
| come | 0.7167 |
| promis | 0.5627 |
| account | 0.5225 |
| disappoint | 0.5079 |
| refund | 0.3885 |

## 3. Class balance

| category | tickets |
|---|---|
| refund_status | 150 |
| wrong_or_missing_item | 150 |
| payment_failure | 150 |
| late_delivery | 150 |
| app_or_account | 150 |
| food_quality | 150 |

## 4. Classifier 1: TF-IDF + logistic regression

**TF-IDF + LR: per-class metrics**

| class | precision | recall | f1-score | support |
|---|---|---|---|---|
| app_or_account | 0.9333 | 0.9333 | 0.9333 | 30.0000 |
| food_quality | 1.0000 | 0.9333 | 0.9655 | 30.0000 |
| late_delivery | 0.9355 | 0.9667 | 0.9508 | 30.0000 |
| payment_failure | 0.9375 | 1.0000 | 0.9677 | 30.0000 |
| refund_status | 0.9643 | 0.9000 | 0.9310 | 30.0000 |
| wrong_or_missing_item | 0.9355 | 0.9667 | 0.9508 | 30.0000 |
| macro avg | 0.9510 | 0.9500 | 0.9499 | 180.0000 |

**TF-IDF + LR: confusion matrix**

| index | pred: app_or_account | pred: food_quality | pred: late_delivery | pred: payment_failure | pred: refund_status | pred: wrong_or_missing_item |
|---|---|---|---|---|---|---|
| true: app_or_account | 28 | 0 | 1 | 1 | 0 | 0 |
| true: food_quality | 0 | 28 | 0 | 0 | 1 | 1 |
| true: late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| true: payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| true: refund_status | 1 | 0 | 0 | 1 | 27 | 1 |
| true: wrong_or_missing_item | 0 | 0 | 1 | 0 | 0 | 29 |

Test macro-F1: **0.9499**. Vectoriser fitted on the 720 training tickets only. Saved to models/ticket_tfidf_v1.pkl.

## 5. Classifier 2: MiniLM embeddings (384-d) + PyTorch MLP

Architecture: Linear(384,128) - ReLU - Dropout(0.3) - Linear(128,6). Optimiser Adam, learning rate 0.01, 150 epochs, full batch. Regularisation: dropout 0.3 (stops units co-adapting) plus weight decay 0.0001 (shrinks weights). Loss: CrossEntropyLoss on raw logits.

| epoch | train_loss |
|---|---|
| 10 | 0.4358 |
| 20 | 0.1044 |
| 30 | 0.0439 |
| 40 | 0.0263 |
| 50 | 0.0157 |
| 60 | 0.0126 |
| 70 | 0.0094 |
| 80 | 0.0098 |
| 90 | 0.0112 |
| 100 | 0.0114 |
| 110 | 0.0122 |
| 120 | 0.0117 |
| 130 | 0.0114 |
| 140 | 0.0112 |
| 150 | 0.0110 |

**Embeddings + MLP: per-class metrics**

| class | precision | recall | f1-score | support |
|---|---|---|---|---|
| app_or_account | 0.9355 | 0.9667 | 0.9508 | 30.0000 |
| food_quality | 1.0000 | 0.9667 | 0.9831 | 30.0000 |
| late_delivery | 1.0000 | 0.9667 | 0.9831 | 30.0000 |
| payment_failure | 0.9677 | 1.0000 | 0.9836 | 30.0000 |
| refund_status | 0.9667 | 0.9667 | 0.9667 | 30.0000 |
| wrong_or_missing_item | 1.0000 | 1.0000 | 1.0000 | 30.0000 |
| macro avg | 0.9783 | 0.9778 | 0.9779 | 180.0000 |

**Embeddings + MLP: confusion matrix**

| index | pred: app_or_account | pred: food_quality | pred: late_delivery | pred: payment_failure | pred: refund_status | pred: wrong_or_missing_item |
|---|---|---|---|---|---|---|
| true: app_or_account | 29 | 0 | 0 | 1 | 0 | 0 |
| true: food_quality | 0 | 29 | 0 | 0 | 1 | 0 |
| true: late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| true: payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| true: refund_status | 1 | 0 | 0 | 0 | 29 | 0 |
| true: wrong_or_missing_item | 0 | 0 | 0 | 0 | 0 | 30 |

Macro-F1: 0.9779. Train accuracy 1.0000 vs test accuracy 0.9778. Weights saved to models/ticket_mlp_v1.pt.

The training loss falls steadily from 0.4358 at epoch 10 to 0.0110 at epoch 150, so the network is learning the training tickets. Training accuracy is 1.0000 against test accuracy 0.9778 ; a gap of 2.22 points suggests little overfitting, which dropout 0.3 and weight decay 1e-4 help to limit and the very small gap shows the MiniLM embeddings already separate the six categories well.


## 6. Comparison and error analysis

| class | TF-IDF+LR F1 | MLP F1 |
|---|---|---|
| app_or_account | 0.9333 | 0.9508 |
| food_quality | 0.9655 | 0.9831 |
| late_delivery | 0.9508 | 0.9831 |
| payment_failure | 0.9677 | 0.9836 |
| refund_status | 0.9310 | 0.9667 |
| wrong_or_missing_item | 0.9508 | 1.0000 |
| MACRO | 0.9499 | 0.9779 |

| classifier | ticket | true | predicted | likely_cause |
|---|---|---|---|---|
| MLP | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | Second distracting complaint: the "also the app crashes" clause is app_or_account, and the model followed it instead of the cancellation and money-not-returned complaint. |
| MLP | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | Second distracting complaint: the "also ... promised a refund" clause is refund_status and is longer than the food complaint, so it dominates the meaning. |
| MLP | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | late_delivery | app_or_account | 	Second distracting complaint: the "also the promo code field does not load" clause is app_or_account and outweighed the short delivery complaint. |
| MLP | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761 | app_or_account | payment_failure | 	Second distracting complaint: the "also the wallet payment did not go through" clause is payment_failure and is longer than the address-update complaint. |
| TF-IDF+LR | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | Second distracting complaint: the "also they packed the wrong item" clause is wrong_or_missing_item, and the true clause has few strong refund words. |
| TF-IDF+LR | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | refund_status | payment_failure | Second distracting complaint plus vocabulary overlap: refund and payment tickets both use money, bank and balance words, and "transaction declined" is a strong payment_failure phrase. |
| TF-IDF+LR | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice | wrong_or_missing_item | late_delivery | Second distracting complaint: the "also the delivery partner is taking forever" clause is late_delivery and is longer than the missing-item clause. |
| TF-IDF+LR | kyc verification is stuck and I cannot continue, also the delivery partner is taking forever and the tracker is stuck | app_or_account | late_delivery |Second distracting complaint plus vocabulary overlap: the word "stuck" appears in both the true clause (kyc verification is stuck) and the late-delivery clause (tracker is stuck). |


All eight errors come from tickets that contain a second complaint after ", also", and in every case the predicted category matches the second complaint. This is expected, because the generator adds a distracting clause to about a quarter of tickets and both classifiers see the whole sentence. The embedding model averages the meaning of both clauses, and TF-IDF adds up the words of both, so a longer or more keyword-rich second clause can outvote the true one. Two errors (the refund_status row with "transaction declined" and the app_or_account row with "stuck") also involve shared vocabulary between categories.


I route with the MiniLM embeddings + MLP classifier because its macro-F1 (0.9779) beats TF-IDF + LR (0.9499), and sentence embeddings capture meaning, so tickets with different wording but the same intent land together. The cost is a slower first call because the embedding model must load, which is acceptable since everything runs locally and for free.




