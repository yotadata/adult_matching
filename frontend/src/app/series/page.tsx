import { CatalogIndex, catalogIndexMetadata } from '@/components/CatalogPage';

export const dynamic = 'force-dynamic';
export const metadata = catalogIndexMetadata('series');

export default function Page() {
  return <CatalogIndex kind="series" />;
}
