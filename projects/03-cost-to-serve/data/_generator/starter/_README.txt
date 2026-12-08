PROBLEM 8  -  Cost to Serve      STARTER EXTRACT

WHAT YOU ARE GIVEN
  Orders_Extract.csv           ISO dates, CamelCase headers.
  Delivery_Events_Extract.csv  DD/MM/YYYY, headers with spaces.
  Service_Events_Extract.csv   Mon DD YYYY, lowercase with underscores.
  Customer_Master_Extract.csv  the reference the three sources join to.
  Rate_Cards_Extract.csv       stepped delivery, pick and service rates.
  Parameters.csv               the scale your data must reach.

  A sample only. Prices, margins, rates, band edges, order patterns, how
  many units make a pallet, and which driver apportions each cost pool
  are yours to set and defend.

WHAT YOU MUST PRODUCE
  - The consolidation, in Power Query.
  - A dimensional model. The problem statement names the dimensions and the
    fact grain. Decide what stays an attribute of which one.
  - The break-even order size for every customer.
  - Extend to the scale in Parameters.csv.

WHAT TO PRESERVE
  Three layouts and three date formats. Only the service file carries
  minutes, only the delivery file carries pallets. Keep all of it as you
  extend.

  The delivery zone belongs to the customer. The rate belongs to a zone
  and a band together, not to either alone.

  Rates step. A band's rate applies across the whole band, so one more
  pallet or one more unit can cost nothing or can cost a full step.
