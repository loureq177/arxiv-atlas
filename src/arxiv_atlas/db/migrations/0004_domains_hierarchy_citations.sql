-- Multi-domain atlases, macro-area topic grouping, and cached paper citation counts.

ALTER TABLE topic_runs
    ADD COLUMN IF NOT EXISTS name text NOT NULL DEFAULT 'Machine Learning',
    ADD COLUMN IF NOT EXISTS domain_keys text[] NOT NULL DEFAULT ARRAY['ml'],
    ADD COLUMN IF NOT EXISTS categories text[] NOT NULL DEFAULT ARRAY['cs.LG', 'cs.CL', 'cs.AI', 'stat.ML'];

ALTER TABLE topics
    ADD COLUMN IF NOT EXISTS parent_label text;

ALTER TABLE papers
    ADD COLUMN IF NOT EXISTS citation_count integer,
    ADD COLUMN IF NOT EXISTS citations_updated_at timestamptz;
