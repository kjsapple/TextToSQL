CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE customers (
    customer_id SERIAL PRIMARY KEY,
    full_name   TEXT NOT NULL,
    city        TEXT NOT NULL,
    segment     TEXT NOT NULL, -- 'Retail', 'SMB', 'Enterprise'
    signup_date DATE NOT NULL
);

CREATE TABLE products (
    product_id   SERIAL PRIMARY KEY,
    product_name TEXT NOT NULL,
    category     TEXT NOT NULL,
    unit_price   NUMERIC(10, 2) NOT NULL
);

CREATE TABLE orders (
    order_id     SERIAL PRIMARY KEY,
    customer_id  INT NOT NULL REFERENCES customers(customer_id),
    order_date   DATE NOT NULL,
    shipped_date DATE,
    status       TEXT NOT NULL -- 'delivered', 'shipped', 'cancelled'
);

CREATE TABLE order_items (
    item_id    SERIAL PRIMARY KEY,
    order_id   INT NOT NULL REFERENCES orders(order_id),
    product_id INT NOT NULL REFERENCES products(product_id),
    quantity   INT NOT NULL,
    unit_price NUMERIC(10, 2) NOT NULL
);

CREATE TABLE payments (
    payment_id     SERIAL PRIMARY KEY,
    order_id       INT NOT NULL REFERENCES orders(order_id),
    payment_method TEXT NOT NULL, -- 'UPI', 'Card', 'NetBanking'
    amount_paid    NUMERIC(10, 2) NOT NULL,
    payment_status TEXT NOT NULL  -- 'completed', 'refunded', 'failed'
);

-- Seed customers
INSERT INTO customers (full_name, city, segment, signup_date) VALUES
('Aarav Mehta', 'Bengaluru', 'Enterprise', '2026-08-12'),
('Priya Nair', 'Hyderabad', 'Retail', '2026-09-03'),
('Rohan Kulkarni', 'Pune', 'SMB', '2026-10-05'),
('Sneha Iyer', 'Chennai', 'Retail', '2026-10-19'),
('Kabir Sharma', 'Delhi', 'SMB', '2026-11-02');

-- Seed products
INSERT INTO products (product_name, category, unit_price) VALUES
('Studio Monitor Headphones', 'Electronics & Audio', 14500.00),
('Mechanical Keyboard Pro', 'Electronics & Audio', 8500.00),
('Smart Air Purifier', 'Home Appliances', 18000.00),
('Ergonomic Desk Lamp', 'Home Appliances', 3200.00),
('USB-C Docking Station', 'Computer Accessories', 6400.00);

-- Seed orders (Oct–Nov 2026, with order_date vs shipped_date crossing months)
INSERT INTO orders (customer_id, order_date, shipped_date, status) VALUES
(1, '2026-10-10', '2026-10-12', 'delivered'),
(1, '2026-10-29', '2026-11-02', 'delivered'),
(2, '2026-10-04', '2026-10-05', 'delivered'),
(2, '2026-10-14', '2026-10-15', 'delivered'),
(2, '2026-10-22', '2026-10-24', 'delivered'),
(3, '2026-10-18', '2026-10-20', 'cancelled'),
(4, '2026-11-05', '2026-11-07', 'delivered'),
(5, '2026-11-15', NULL, 'shipped');

-- Seed order_items (Customer 1 = high spend, Customer 2 = high order frequency)
INSERT INTO order_items (order_id, product_id, quantity, unit_price) VALUES
(1, 1, 2, 14500.00),
(1, 3, 1, 18000.00),
(2, 3, 2, 18000.00),
(3, 4, 1, 3200.00),
(4, 5, 1, 6400.00),
(5, 2, 1, 8500.00),
(6, 1, 1, 14500.00),
(7, 2, 2, 8500.00),
(8, 5, 1, 6400.00);

-- Seed payments
INSERT INTO payments (order_id, payment_method, amount_paid, payment_status) VALUES
(1, 'NetBanking', 47000.00, 'completed'),
(2, 'Card', 36000.00, 'completed'),
(3, 'UPI', 3200.00, 'completed'),
(4, 'UPI', 6400.00, 'completed'),
(5, 'UPI', 8500.00, 'completed'),
(6, 'Card', 14500.00, 'refunded'),
(7, 'UPI', 17000.00, 'completed'),
(8, 'UPI', 6400.00, 'completed');

-- Read-only role for safe LLM-generated SQL execution
CREATE ROLE sql_reader WITH LOGIN PASSWORD 'readonly_pass';
GRANT CONNECT ON DATABASE ecommerce_db TO sql_reader;
GRANT USAGE ON SCHEMA public TO sql_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO sql_reader;