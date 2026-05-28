class CreatePredictions < ActiveRecord::Migration[7.1]
  def change
    create_table :predictions do |t|
      t.string :job_id, null: false
      t.jsonb :request, null: false
      t.jsonb :response, null: false
      t.integer :latency_ms, null: false
      t.string :model_version, null: false
      t.timestamps
    end
    add_index :predictions, :job_id
  end
end
