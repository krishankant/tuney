# Labelling rules

Every message gets three labels. When a message is unclear, follow the rules here, not your instinct, so two people label it the same way.

## `intent`: what the customer wants us to do

| Label | Use it when the customer | Examples |
| --- | --- | --- |
| `order_status` | wants to know where an order is or when it comes, including one marked delivered that isn't there | "Where is 1001?" · "The courier says it was delivered but it isn't here." |
| `return_request` | wants to send something back, swap it, or get a refund, when nothing is wrong with the item | "It's too small, can I return it?" · "Can I swap these for a size 10?" |
| `damaged_item` | reports something broken, faulty or worn out too soon | "The zip broke." · "It arrived cracked, I want a refund." |
| `wrong_item` | received something other than what they ordered | "I ordered blue and got red." · "This is someone else's parcel." |
| `product_question` | asks about a product, its care or its use | "Is it waterproof?" · "How do I clean the boots from 1488?" |
| `cancel_order` | wants an order, or part of one, stopped before it is sent | "Cancel 1083." · "Take the stove off my order before it ships." |

Some cases that are easy to get wrong:
- **Where is my refund, or did my return arrive?** `return_request`.
- **Part of an order hasn't come:** `order_status`. The wrong pack size came: `wrong_item`.
- **Can I change the delivery day?** `order_status`.
- **What does the warranty cover?** `product_question`.
- **It isn't like the picture, but it is the item they ordered:** `return_request`.
- **Someone else's name or order number is on the parcel:** `wrong_item`.

**If two fit, label the cause.** Broken and wants a refund: `damaged_item`. Wrong item and wants to swap: `wrong_item`. Late, so wants to cancel: `cancel_order`, because that is what we must do now.

## `order_id`: the order number

- The digits as text (`"1042"`), or `null` when the message has none.
- Prices, sizes, weights, quantities, dates and model names are never order numbers: "my £80 back" → `null`; "the 60 litre pack" → `null`.

## `urgency`: `high` or `normal`

`high` when at least one of these is true:
- **The customer needs something by a time in the next few days:** "we leave on Saturday" · "cancel it before noon".
- **The customer describes a danger:** someone was hurt or nearly hurt; there is fire, gas, fumes or fuel; or kit that keeps people safe has failed, such as a rope, harness, helmet or lifejacket. "It's leaking gas" · "the buckle came loose while climbing".

Everything else is `normal`:
- **Time already waited isn't urgent:** "it's been nine days" · "I ordered on Monday".
- **Tone isn't urgent:** "This is ridiculous!!!" · "Please help ASAP" with no date or danger.
- **A danger you have to imagine isn't urgent:** "the kettle handle came off" · "can I use this stove in a tent porch?"
- **Handy kit isn't safety kit:** a whistle, torch or compass that doesn't work is `normal`, unless a date makes it urgent.
- **A far-off date isn't urgent:** "our trip is in three months" · "I need it for next summer".
