import { CatalogIndex, catalogIndexMetadata } from '@/components/CatalogPage';

export const dynamic = 'force-dynamic';
export const metadata = catalogIndexMetadata('maker');

export default function Page() {
  return <CatalogIndex kind="maker" />;
}
