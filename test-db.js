require('dotenv').config();
const { Pool } = require('pg');
const pool = new Pool({ connectionString: process.env.DATABASE_URL });

async function test() {
  try {
    console.log('Testing DB connection...');
    const res = await pool.query('SELECT 1 as val');
    console.log('DB Connection successful:', res.rows[0]);
    
    console.log('Checking tables...');
    const tables = await pool.query(`
      SELECT table_name 
      FROM information_schema.tables 
      WHERE table_schema='public'
    `);
    console.log('Tables found:', tables.rows.map(r => r.table_name).join(', '));
  } catch (e) {
    console.error('DB Test failed:', e);
  } finally {
    await pool.end();
  }
}
test();
